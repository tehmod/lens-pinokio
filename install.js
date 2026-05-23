const optionalHfTransfer = "python -c \"import subprocess, sys; print('Installing optional hf_transfer download accelerator...'); code = subprocess.call([sys.executable, '-m', 'uv', 'pip', 'install', 'hf_transfer']); print('hf_transfer installed.' if code == 0 else 'hf_transfer unavailable; continuing with standard Hugging Face downloads.'); sys.exit(0)\""
const torchSelfTest = "python -c \"import torch; print('Torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')\""

module.exports = {
  requires: {
    bundle: "ai"
  },
  run: [
    {
      method: "shell.run",
      params: {
        message: "git clone https://github.com/microsoft/Lens app"
      }
    },
    {
      method: "fs.copy",
      params: {
        src: "pinokio_demo.py",
        dest: "app/pinokio_demo.py"
      }
    },
    {
      method: "shell.run",
      params: {
        conda: {
          path: "env",
          python: "python=3.12"
        },
        path: "app",
        env: {
          PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
          TOKENIZERS_PARALLELISM: "false"
        },
        message: [
          "python -m pip install -U pip uv",
          "python -m uv pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128",
          "python -m uv pip install -r requirements.txt --prerelease=allow",
          optionalHfTransfer,
          torchSelfTest
        ]
      }
    }
  ]
}
