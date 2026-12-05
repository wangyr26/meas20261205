import hashlib
import json
import platform
from pathlib import Path

def write_meta(out_dir, config_path=None, seed=None, extra=None, name="meta.json"):
    import numpy
    import scipy
    info = dict(
        config=Path(config_path).name if config_path else None,
        config_sha256=hashlib.sha256(Path(config_path).read_bytes()).hexdigest() if config_path else None,
        seed=seed, python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
    )
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        pass
    info.update(extra or {})
    out = Path(out_dir) / name
    out.write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return info
