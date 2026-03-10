"""
This script was initially designed to process a parameter loading logic, if training mode is enabled
"""


from pathlib import Path
import numpy as np
from typing import Optional, Tuple


try:
    import torch
    HAS_TORCH = True
except Exception:
    torch = None
    HAS_TORCH = False

def _to_numpy(x):
    if HAS_TORCH and isinstance(x, torch.Tensor):
        return x.cpu().numpy().astype(np.float64)
    return np.asarray(x).astype(np.float64)

def file_finder(load_arg: str, rho: float, seed: int) -> Optional[Path]:
    if load_arg is None:
        return None
    p = Path(load_arg)
    
    if p.is_file():
        return p
    if p.is_dir():
        
        patterns = [
            f"model_rho{rho}_seed_{seed}.*",
            f"rho_{rho}_seed_{seed}.*",
            "*.npz",
            "*.pt",
            "*.pth",
        ]
        for pat in patterns:
            found = list(p.glob(pat))
            if found:
                return found[0]
    return None

def param_loaDer(load_arg: Optional[str],
                          rho: float,
                          seed: int,
                          model,
                          expected_pattern: Optional[str] = None
                          ) -> Tuple[bool, dict]:
    """
    Tries to load parameters into model from a given path
    """
    
    if load_arg is None:
        return False, {"reason": "no load_arg provided"}

    candidate = None
    if expected_pattern and Path(load_arg).is_dir():
        cand = Path(load_arg) / expected_pattern
        if cand.exists():
            candidate = cand
    if candidate is None:
        candidate = file_finder(load_arg, rho, seed) or Path(load_arg)

    if candidate is None or not Path(candidate).exists():
        return False, {"reason": "file not found", "path": str(load_arg)}

    candidate = Path(candidate)
    loaded_keys = []
    try:
        suf = candidate.suffix.lower()
        if suf == ".npz":
            data = np.load(candidate, allow_pickle=True)
            for key in ("W_hh", "W_xh", "W_hy", 
                        "b_h", "b_y", "h0", "W"):
                if key in data:
                    val = _to_numpy(data[key])
                    if key in ("W_hh", "W"):
                        try:
                            model.W_hhMatrix(val)
                        except Exception:
                            setattr(model, "W_hh", val)
                    else:
                        setattr(model, key, val)
                    loaded_keys.append(key)

        elif suf in (".pt", ".pth"):
            if not HAS_TORCH:
                return False, {"reason": "torch not available", "path": str(candidate)}
            state = torch.load(str(candidate), map_location="cpu")
            
            def find_key(sub):
                for k in state.keys():
                    if k == sub or sub in k:
                        return k
                return None

            for key in ("W_hh", "W_xh", "W_hy", 
                        "b_h", "b_y", "h0"):
                k = find_key(key)
                
                if k is not None:
                    val = _to_numpy(state[k])
                    if key == "W_hh":
                        try:
                            model.W_hhMatrix(val)
                        except Exception:
                            setattr(model, "W_hh", val)
                    else:
                        setattr(model, key, val)
                    loaded_keys.append(k)

    except Exception as e:
        return False, {"reason": f"exception during load: {e}", "path": str(candidate)}

    return (len(loaded_keys) > 0), {"path": str(candidate), "loaded_keys": loaded_keys}