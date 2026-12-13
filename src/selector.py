from dataclasses import asdict, dataclass
import json
from pathlib import Path
import cv2
import numpy as np
from src.binarize import apply_binarizer
from src.preprocess import preprocess_image


@dataclass
class SelectorConfig:
    eta_min: float = 0.65
    illum_max: float = 0.35
    clean_method: str = "otsu"
    local_method: str = "adaptive"
    kernel_size: int = 51
    use_warp: bool = True
    use_shadow_removal: bool = True

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SelectorConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def compute_otsu_eta(gray: np.ndarray) -> float:
    """Compute Otsu histogram separability eta = sigma_B^2(t*) / sigma_T^2 in [0, 1]."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.uint8, copy=False)

    hist = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0

    p = hist / total
    bins = np.arange(256, dtype=np.float64)
    omega0 = np.cumsum(p)
    omega1 = 1.0 - omega0
    mu_k = np.cumsum(p * bins)
    mu_t = mu_k[-1]

    sigma_t2 = float(np.sum(p * (bins - mu_t) ** 2))
    if sigma_t2 < 1e-12:
        return 0.0

    valid = (omega0 > 1e-12) & (omega1 > 1e-12)
    if not np.any(valid):
        return 0.0

    sigma_b2 = np.zeros_like(omega0)
    sigma_b2[valid] = (
        (mu_t * omega0[valid] - mu_k[valid]) ** 2
        / (omega0[valid] * omega1[valid])
    )
    eta = float(np.max(sigma_b2[valid]) / sigma_t2)
    return float(np.clip(eta, 0.0, 1.0))


def choose_binarizer(
    eta: float, i_illum: float, config: SelectorConfig | None = None
) -> str:
    """Route to global Otsu on clean bimodal pages, otherwise local binarizer."""
    cfg = config or SelectorConfig()
    if eta >= cfg.eta_min and i_illum <= cfg.illum_max:
        return cfg.clean_method
    return cfg.local_method


def enhance_document(
    img_bgr: np.ndarray,
    config: SelectorConfig | None = None,
    binarizer_kwargs: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Full adaptive pipeline: warp -> shadow division -> (eta, I_illum) routing -> binarize."""
    cfg = config or SelectorConfig()
    proc, pre_info = preprocess_image(
        img_bgr,
        use_warp=cfg.use_warp,
        use_shadow_removal=cfg.use_shadow_removal,
        kernel_size=cfg.kernel_size,
    )
    eta = compute_otsu_eta(proc)
    i_illum = float(pre_info["i_illum"])
    chosen = choose_binarizer(eta, i_illum, cfg)

    binary = apply_binarizer(proc, chosen, **(binarizer_kwargs or {}))
    meta = {
        "warped": pre_info["warped"],
        "i_illum": round(i_illum, 4),
        "eta": round(eta, 4),
        "selected_method": chosen,
    }
    return binary, meta
