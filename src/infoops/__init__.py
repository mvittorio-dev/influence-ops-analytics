"""infoops — narrative and coordinated-behaviour analytics for social-media data."""
from .text import normalize, near_duplicates
from .narratives import fit_narratives, narrative_bursts
from .coordination import cosharing_network, coordinated_communities
from .accounts import account_features, automation_score, redflag_score
from .x_api import parse_x_v2
from .synthetic import make_corpus

__all__ = ["normalize", "near_duplicates", "fit_narratives", "narrative_bursts", "cosharing_network",
           "coordinated_communities", "account_features", "automation_score", "redflag_score", "parse_x_v2", "make_corpus"]
__version__ = "0.1.0"
