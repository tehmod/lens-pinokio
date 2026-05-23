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
          "uv pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128",
          "uv pip install -r requirements.txt --prerelease=allow",
          "uv pip install hf_transfer"
        ]
      }
    }
  ]
}
