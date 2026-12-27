"""Stable identities for figures; use labels and markers as well as colour."""

FRAMEWORK_COLORS = {
    "AdaStop": "#808000",
    "F-Oracle": "#000080",
    "CUSUM-RL": "#DDA0DD",
    "DLBT": "#008000",
    "MDPMorph": "#B56576",
    "QD-Testing": "#580F41",
    "STARLA": "#069AF3",
    "Indago": "#40E0D0",
    "AlphaTest": "#9A0EEA",
    "NR-RL": "#9ACD32",
    "SBF": "#FE420F",
    "MDPFuzz": "#EE82EE",
    "pi-Fuzz": "#808080",
    "GMBT": "#C79FEF",
    "CureFuzz": "#E50000",
    "RLMutation": "#15B01A",
    "FS": "#DAA520",
    "μPRL": "#3357A6",
}

ENVIRONMENT_COLORS = {
    "Taxi-v3": "#0072B2",
    "FrozenLake-v1": "#56B4E9",
    "Connect4": "#D55E00",
    "CartPole-v1": "#009E73",
    "LunarLander-v2": "#CC79A7",
    "Crafter": "#E69F00",
    "Pendulum-v1": "#6A3D9A",
}

FRAMEWORK_STYLES = {
    "AdaStop": ("-", "o"), "F-Oracle": ("--", "o"),
    "CUSUM-RL": ("-.", "o"), "DLBT": (":", "o"),
    "QD-Testing": ("-", "s"), "STARLA": ("--", "s"),
    "Indago": ("-.", "s"), "AlphaTest": (":", "s"),
    "NR-RL": ("-", "^"), "SBF": ("--", "^"),
    "MDPFuzz": ("-.", "^"), "pi-Fuzz": (":", "^"),
    "GMBT": ("-", "D"), "CureFuzz": ("--", "D"),
    "RLMutation": ("-.", "D"), "FS": (":", "D"),
    "MDPMorph": ("-", "v"), "μPRL": ("--", "v"),
}

ALIASES = {"muPRL": "μPRL", "MUPRL": "μPRL", "µPRL": "μPRL",
           "pi-Fuzzing": "pi-Fuzz", "QDTesting": "QD-Testing"}


def framework_color(name):
    """Unknown labels are errors, so a typo cannot silently change a colour."""
    return FRAMEWORK_COLORS[ALIASES.get(name, name)]
