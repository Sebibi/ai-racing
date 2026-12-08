import logging

import torch
import torchrl

from ai_racing.logging import configure_logging

logger = logging.getLogger("ai_racing")


def main() -> None:
    configure_logging()
    logger.info("PyTorch %s, TorchRL %s", torch.__version__, torchrl.__version__)
    logger.info(
        "CUDA available=%s, build=%s",
        torch.cuda.is_available(),
        torch.version.cuda,
    )


if __name__ == "__main__":
    main()
