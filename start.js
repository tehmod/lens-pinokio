module.exports = async (kernel) => {
  const port = await kernel.port()
  return {
    requires: {
      bundle: "ai"
    },
    daemon: true,
    run: [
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
          conda: "env",
          path: "app",
          env: {
            HF_HUB_ENABLE_HF_TRANSFER: "1",
            PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
            TOKENIZERS_PARALLELISM: "false"
          },
          message: `python pinokio_demo.py --host 127.0.0.1 --port ${port}`,
          on: [{
            event: "/(http:\\/\\/[0-9.:]+)/",
            done: true
          }]
        }
      },
      {
        method: "local.set",
        params: {
          url: "{{input.event[1]}}"
        }
      }
    ]
  }
}
