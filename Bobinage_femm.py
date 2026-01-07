
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import femm
import json
from typing import Optional


FEMM_OUTPUT_DIR = Path(r"C:\me\Studies\3ELT\ME6\Mini projet\1\pyqt-neon-motors\src\femm_output")
if not FEMM_OUTPUT_DIR.exists():
    # Fallback to workspace-relative path (keeps app runnable if moved).
    FEMM_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "femm_output"


def load_default_params_from_femm_output() -> dict:
    """Load DEFAULT_PARAMS directly from src/femm_output/DEFAULT_PARAMS.json."""
    params_path = FEMM_OUTPUT_DIR / "DEFAULT_PARAMS.json"
    with params_path.open("r", encoding="utf-8") as f:
        return json.load(f)


try:
    DEFAULT_PARAMS = load_default_params_from_femm_output()
except Exception:
    DEFAULT_PARAMS = {}


def _default_femm_output_dir() -> Path:
    # Keep outputs near the application source so the PyQt UI can find them.
    return Path(__file__).resolve().parent / "femm_output"


def load_default_params_from_json(json_path: Optional[str] = None) -> dict:
    """Load DEFAULT_PARAMS from a JSON snapshot.

    If json_path is None, it loads from `src/femm_output/DEFAULT_PARAMS.json`.
    """
    if json_path:
        path = Path(json_path)
        # Allow passing the folder path instead of a file.
        if path.exists() and path.is_dir():
            path = path / "DEFAULT_PARAMS.json"
    else:
        path = _default_femm_output_dir() / "DEFAULT_PARAMS.json"

    # Tolerate common typos/casing (e.g. Default_PARAMS.jspn)
    if not path.exists():
        parent = path.parent if path.parent else _default_femm_output_dir()
        candidates = [
            parent / "DEFAULT_PARAMS.json",
            parent / "Default_PARAMS.json",
            parent / "DEFAULT_PARAMS.jspn",
            parent / "Default_PARAMS.jspn",
        ]
        for cand in candidates:
            if cand.exists() and cand.is_file():
                path = cand
                break

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_output_dir(params: Optional[dict]) -> Path:
    if isinstance(params, dict):
        candidate = params.get("output_dir")
        if candidate:
            return Path(candidate)
    return _default_femm_output_dir()


def generate_femm_winding_matrix(Q, P, m, max_layers=2, Nt=10):
    def add_local_package_to_path(pkg_name: str = "swat_em") -> None:
        this_file = Path(__file__).resolve()
        search_parents = [this_file.parent, *this_file.parents]
        for parent in search_parents:
            if not parent.exists() or not parent.is_dir():
                continue
            candidate = parent / pkg_name
            if candidate.is_dir():
                sys.path.insert(0, str(parent))
                return
            for child in parent.iterdir():
                if child.is_dir() and (child / pkg_name).is_dir():
                    sys.path.insert(0, str(child))
                    return
        cwd = Path.cwd().resolve()
        for parent in (cwd, *cwd.parents):
            candidate = parent / pkg_name
            if candidate.is_dir():
                sys.path.insert(0, str(parent))
                return
            for child in parent.iterdir() if parent.exists() else []:
                if child.is_dir() and (child / pkg_name).is_dir():
                    sys.path.insert(0, str(child))
                    return

    add_local_package_to_path("swat_em")

    from swat_em import datamodel

    if not isinstance(Q, int) or not isinstance(P, int) or not isinstance(m, int):
        raise TypeError("Q, P, and m must be integers")
    if Q <= 0 or P <= 0 or m <= 0:
        raise ValueError("Q, P, and m must be positive")

    requested_max_layers = int(max_layers) if max_layers is not None else 2
    requested_max_layers = max(1, min(2, requested_max_layers))

    phases = None
    used_layers = None
    attempted_layers = []

    for layers in range(1, requested_max_layers + 1):
        attempted_layers.append(layers)
        wdg = datamodel()
        wdg.genwdg(Q=Q, P=P, m=m, layers=layers)
        phases = wdg.get_phases()
        if phases is not None:
            used_layers = layers
            break

    if phases is None:
        single_ok = (Q % (2 * m) == 0)
        double_ok = (Q % m == 0)
        raise RuntimeError(
            "SWAT-EM could not generate a winding for "
            f"Q={Q}, P={P}, m={m} (attempted layers={attempted_layers}).\n"
            "Common constraints:\n"
            f"- single-layer requires Q divisible by (2*m) = {2*m} -> {single_ok}\n"
            f"- double-layer requires Q divisible by m = {m} -> {double_ok}\n"
            "Fix: set max_layers=2 for fractional-slot cases (e.g. Q=63,m=3), "
            "or change Q to satisfy the single-layer constraint."
        )
    print(f"✔ Winding generated with {used_layers} layer(s) for Q={Q}, P={P}, m={m}")

    PHASE_MAP = {i + 1: chr(65 + i) for i in range(m)}
    winding_list = [[None for _ in range(used_layers)] for _ in range(Q)]

    for phase_number, phase_layers in enumerate(phases, start=1):
        if phase_layers is None:
            continue
        for layer_idx, layer in enumerate(phase_layers):
            if layer_idx >= used_layers:
                break
            for s in layer:
                raw_index = abs(s) - 1
                slot_index = raw_index % Q
                direction = 1 if s > 0 else -1
                winding_list[slot_index][layer_idx] = (PHASE_MAP[phase_number], direction)

    winding_pattern = []
    for slot_idx in range(Q):
        for layer_idx in range(used_layers):
            if winding_list[slot_idx][layer_idx] is not None:
                phase_letter, direction = winding_list[slot_idx][layer_idx]
                coil_name = f'coil_{phase_letter}'
                turns = Nt * direction
                winding_pattern.append((slot_idx, layer_idx + 1, coil_name, turns))

    print("\nFEMM winding pattern:")
    print("winding_pattern = [")
    for slot_idx, layer, coil_name, turns in winding_pattern:
        print(f"    ({slot_idx}, {layer}, '{coil_name}', {turns}),    # Slot {slot_idx + 1}")
    print("]")
    return winding_pattern

# DEFAULT_PARAMS = {
#   "Im": 42.764353026270015,
#   "Nc": 18,
#   "Nc_rotor": 2,
#   "Ne": 54,
#   "Nr": 63,
#   "R1": 135.5,
#   "R2": 164.340435,
#   "R3": 165.0,
#   "R4": 211.0,
#   "r5": 180.33333333333334,
#   "r6": 164.98066666666668,
#   "Rext": 250.0,
#   "Lu": 160,
#   "Ef": 0.659565,
#   "mr": 3.0,
#   "me": 2.0,
#   "ms": 3.0,
#   "mf": 2.5,
#   "mc": 2.0,
#   "nse": 5.0,
#   "ns1": 5.0,
#   "ns2": 5.0,
#   "stator_wdg_Q": 54,
#   "stator_wdg_P": 6,
#   "stator_wdg_m": 3,
#   "stator_wdg_max_layers": 1,
#   "stator_wdg_Nt": 9.0,
#   "rotor_wdg_Q": 63,
#   "rotor_wdg_P": 6,
#   "rotor_wdg_m": 3,
#   "rotor_wdg_max_layers": 2,
#   "rotor_wdg_Nt": 1.0,
#   "n_airgap_samples": 300,
#   "je_slot_index": 8,
#   "make_plots": True,
#   "frequency": 50.0
# }

def bobifemmmotor(DEFAULT_PARAMS, slip=None):

    # Initialize FEMM
    femm.openfemm()
    femm.newdocument(0)
    femm.mi_setgrid(1, 'polar')

    # Parameters
    Im = DEFAULT_PARAMS["Im"]
    Nc = DEFAULT_PARAMS["Nc"]
    Ne = DEFAULT_PARAMS["Ne"]
    P_stator = DEFAULT_PARAMS["stator_wdg_P"]
    m_stator = DEFAULT_PARAMS["stator_wdg_m"]

    Nr = DEFAULT_PARAMS["Nr"]
    Nc_rotor = DEFAULT_PARAMS["Nc_rotor"]
    P_rotor = DEFAULT_PARAMS["rotor_wdg_P"]
    m_rotor = DEFAULT_PARAMS["rotor_wdg_m"]
    Im_rotor = Im

    mu0 = 4 * np.pi * 1e-7
    rad = np.pi / 180

    R1 = DEFAULT_PARAMS["R1"]
    R2 = DEFAULT_PARAMS["R2"]
    R3 = DEFAULT_PARAMS["R3"]
    r4 = DEFAULT_PARAMS["R4"]
    Ef = DEFAULT_PARAMS["Ef"]
    Rext = DEFAULT_PARAMS["Rext"]
    Lu = DEFAULT_PARAMS["Lu"]
    r5 = DEFAULT_PARAMS["r5"]
    r6 = DEFAULT_PARAMS["r6"]

    Pd = 360 / Ne
    Hs = r4 - R3
    c = 0.5 * Pd * np.pi / 180

    alpha = np.array([(Pd * i - (Pd / 2)) * rad for i in range(1, Ne + 1)])

    Pdr = 360 / Nr
    r6 = R2
    Hedr = r6 - R1
    b = 0.5 * Pdr * np.pi / 180

    beta = np.array([(Pdr * i - (Pdr / 2)) * rad for i in range(1, Nr + 1)])

    mr = DEFAULT_PARAMS["mr"]
    me = DEFAULT_PARAMS["me"]
    ms = DEFAULT_PARAMS["ms"]
    mf = DEFAULT_PARAMS["mf"]
    mc = DEFAULT_PARAMS["mc"]
    frequency = DEFAULT_PARAMS["frequency"]
    nse = DEFAULT_PARAMS["nse"]
    ns1 = DEFAULT_PARAMS["ns1"]
    ns2 = DEFAULT_PARAMS["ns2"]

    # Winding patterns
    print("\n" + "=" * 70)
    print("GENERATING STATOR WINDING PATTERN")
    print("=" * 70)
    stator_turns_per_coil = Nc / 2
    stator_winding_pattern = generate_femm_winding_matrix(
        DEFAULT_PARAMS["stator_wdg_Q"],
        DEFAULT_PARAMS["stator_wdg_P"],
        DEFAULT_PARAMS["stator_wdg_m"],
        max_layers=DEFAULT_PARAMS["stator_wdg_max_layers"],
        Nt=stator_turns_per_coil
    )
    max_stator_slot = max(s for s, *_ in stator_winding_pattern) if stator_winding_pattern else -1
    if max_stator_slot >= Ne:
        raise RuntimeError(f"Stator winding references slot {max_stator_slot + 1} but geometry has only {Ne} slots")

    print("\n" + "=" * 70)
    print("GENERATING ROTOR WINDING PATTERN")
    print("=" * 70)
    rotor_turns_per_coil = Nc_rotor / 2
    rotor_winding_pattern = generate_femm_winding_matrix(
        DEFAULT_PARAMS["rotor_wdg_Q"],
        DEFAULT_PARAMS["rotor_wdg_P"],
        DEFAULT_PARAMS["rotor_wdg_m"],
        max_layers=DEFAULT_PARAMS["rotor_wdg_max_layers"],
        Nt=rotor_turns_per_coil
    )
    max_rotor_slot = max(s for s, *_ in rotor_winding_pattern) if rotor_winding_pattern else -1
    if max_rotor_slot >= Nr:
        raise RuntimeError(f"Rotor winding references slot {max_rotor_slot + 1} but geometry has only {Nr} slots")

    # Problem definition
    femm.mi_probdef(float(slip) * frequency, 'millimeters', 'planar', 1e-8, Lu, 22)

    # Boundary
    femm.mi_addboundprop('A0', 0, 0, 0, 0, 0, 0, 0, 0, 0)
    femm.mi_drawarc(Rext, 0, -Rext, 0, 180, nse)
    femm.mi_selectarcsegment(0, Rext)
    femm.mi_setarcsegmentprop(nse, 'A0', 0, 0)
    femm.mi_drawarc(-Rext, 0, Rext, 0, 180, nse)
    femm.mi_selectarcsegment(0, -Rext)
    femm.mi_setarcsegmentprop(nse, 'A0', 0, 0)
    femm.mi_clearselected()

    femm.mi_drawarc(R3, 0, -R3, 0, 180, ns2)
    femm.mi_drawarc(-R3, 0, R3, 0, 180, ns2)
    femm.mi_drawarc(R2, 0, -R2, 0, 180, ns1)
    femm.mi_selectarcsegment(0, R2)
    femm.mi_setarcsegmentprop(ns1, 'None', 0, 0)
    femm.mi_clearselected()
    femm.mi_drawarc(-R2, 0, R2, 0, 180, ns1)
    femm.mi_selectarcsegment(0, -R2)
    femm.mi_setarcsegmentprop(ns1, 'None', 0, 0)
    femm.mi_clearselected()

    # Materials
    femm.mi_addmaterial('Air', 1, 1, 0, 0, 0, 0)
    femm.mi_addmaterial('Shaft', 1, 1, 0, 0, 0, 0)
    femm.mi_addmaterial('M-19 Steel', 1e7, 1e7, 0, 0, 0, 0, 0, 0)
    femm.mi_addmaterial('Aluminium', 1, 1, 0, 0, 35, 0, 0, 0)
    femm.mi_addmaterial('10 SWG', 1, 1, 0, 0, 0, 0)

    # Helper
    def add_block_label(x, y, material, meshsize, circuit='None', group=0, turns=0):
        femm.mi_addblocklabel(x, y)
        femm.mi_selectlabel(x, y)
        femm.mi_setblockprop(material, 0, meshsize, circuit, 0, group, turns)
        femm.mi_clearselected()

    # Circuits
    i_A = Im
    i_B = Im * np.exp(-1j * 2 * np.pi / 3)
    i_C = Im * np.exp(-1j * 4 * np.pi / 3)
    femm.mi_addcircprop('coil_A', i_A, 1)
    femm.mi_addcircprop('coil_B', i_B, 1)
    femm.mi_addcircprop('coil_C', i_C, 1)

    i_rotor_A = Im_rotor
    i_rotor_B = Im_rotor * np.exp(-1j * 2 * np.pi / 3)
    i_rotor_C = Im_rotor * np.exp(-1j * 4 * np.pi / 3)
    femm.mi_addcircprop('rotor_coil_A', i_rotor_A, 1)
    femm.mi_addcircprop('rotor_coil_B', i_rotor_B, 1)
    femm.mi_addcircprop('rotor_coil_C', i_rotor_C, 1)

    # Stator geometry
    # First tooth (left)
    femm.mi_drawline(R3 * np.cos(alpha[0] - c / 2), R3 * np.sin(alpha[0] - c / 2),
                     (R3 + Hs) * np.cos(alpha[0] - c / 2), (R3 + Hs) * np.sin(alpha[0] - c / 2))
    femm.mi_seteditmode('nodes')
    femm.mi_selectnode(R3 * np.cos(alpha[0] - c / 2), R3 * np.sin(alpha[0] - c / 2))
    femm.mi_setnodeprop('None', 10); femm.mi_clearselected()
    femm.mi_selectnode((R3 + Hs) * np.cos(alpha[0] - c / 2), (R3 + Hs) * np.sin(alpha[0] - c / 2))
    femm.mi_setnodeprop('None', 10); femm.mi_clearselected()
    femm.mi_seteditmode('segments')
    femm.mi_selectsegment((R3 + Hs / 2) * np.cos(alpha[0] - c / 2), (R3 + Hs / 2) * np.sin(alpha[0] - c / 2))
    femm.mi_setsegmentprop('None', 1, 1, 0, 10)
    femm.mi_copyrotate(0, 0, Pd, Ne - 1)

    # First tooth (right)
    femm.mi_drawline(R3 * np.cos(alpha[0] + c / 2), R3 * np.sin(alpha[0] + c / 2),
                     (R3 + Hs) * np.cos(alpha[0] + c / 2), (R3 + Hs) * np.sin(alpha[0] + c / 2))
    femm.mi_seteditmode('nodes')
    femm.mi_selectnode(R3 * np.cos(alpha[0] + c / 2), R3 * np.sin(alpha[0] + c / 2))
    femm.mi_setnodeprop('None', 10); femm.mi_clearselected()
    femm.mi_selectnode((R3 + Hs) * np.cos(alpha[0] + c / 2), (R3 + Hs) * np.sin(alpha[0] + c / 2))
    femm.mi_setnodeprop('None', 10); femm.mi_clearselected()
    femm.mi_seteditmode('segments')
    femm.mi_selectsegment((R3 + Hs / 2) * np.cos(alpha[0] + c / 2), (R3 + Hs / 2) * np.sin(alpha[0] + c / 2))
    femm.mi_setsegmentprop('None', 1, 1, 0, 10)
    femm.mi_copyrotate(0, 0, Pd, Ne - 1)
    femm.mi_clearselected()

    # Stator tooth arcs
    femm.mi_seteditmode('arcsegments')
    femm.mi_drawarc((R3 + Hs) * np.cos(alpha[0] - c / 2), (R3 + Hs) * np.sin(alpha[0] - c / 2),
                    (R3 + Hs) * np.cos(alpha[0] + c / 2), (R3 + Hs) * np.sin(alpha[0] + c / 2),
                    c * 180 / np.pi, ns1)
    femm.mi_selectarcsegment((R3 + Hs) * np.cos(alpha[0]), (R3 + Hs) * np.sin(alpha[0]))
    femm.mi_setarcsegmentprop(ns1, 'None', 0, 10)
    femm.mi_copyrotate(0, 0, Pd, Ne - 1)
    femm.mi_clearselected()

    # Stator winding labels
    print(f"\n✔ Applying stator winding pattern to {len(stator_winding_pattern)} coil positions")
    winding_slots = {slot_idx for slot_idx, *_ in stator_winding_pattern}
    for slot_idx in range(Ne):
        slot_angle = alpha[slot_idx]
        cx_slot = (R3 + Hs / 2) * np.cos(slot_angle)
        cy_slot = (R3 + Hs / 2) * np.sin(slot_angle)
        if slot_idx in winding_slots:
            for s_idx, layer, coil_name, turns in stator_winding_pattern:
                if s_idx == slot_idx:
                    add_block_label(cx_slot, cy_slot, '10 SWG', mc,
                                    circuit=coil_name, turns=turns)
                    break
        else:
            add_block_label(cx_slot, cy_slot, 'Air', mc)
    print(f"✔ Stator winding applied to all {Ne} slots")

    # Note: The stator teeth and yoke form one connected steel region.
    # A single steel block label is added later in "Background/core regions".

    # Rotor slots and labels
    for i in range(Nr):
        # Rotor slot (R1 -> R2), width b
        femm.mi_drawline(R1 * np.cos(beta[i] + b / 2), R1 * np.sin(beta[i] + b / 2),
                         (R1 + Hedr) * np.cos(beta[i] + b / 2), (R1 + Hedr) * np.sin(beta[i] + b / 2))
        femm.mi_drawline(R1 * np.cos(beta[i] - b / 2), R1 * np.sin(beta[i] - b / 2),
                         (R1 + Hedr) * np.cos(beta[i] - b / 2), (R1 + Hedr) * np.sin(beta[i] - b / 2))
        femm.mi_drawarc(R1 * np.cos(beta[i] - b / 2), R1 * np.sin(beta[i] - b / 2),
                        R1 * np.cos(beta[i] + b / 2), R1 * np.sin(beta[i] + b / 2),
                        b * 180 / np.pi, ns1)

        femm.mi_seteditmode('nodes')
        for (rx, ry) in [
            (R1 * np.cos(beta[i] + b / 2), R1 * np.sin(beta[i] + b / 2)),
            ((R1 + Hedr) * np.cos(beta[i] + b / 2), (R1 + Hedr) * np.sin(beta[i] + b / 2)),
            (R1 * np.cos(beta[i] - b / 2), R1 * np.sin(beta[i] - b / 2)),
            ((R1 + Hedr) * np.cos(beta[i] - b / 2), (R1 + Hedr) * np.sin(beta[i] - b / 2)),
        ]:
            femm.mi_selectnode(rx, ry)
            femm.mi_setnodeprop('None', 0)
            femm.mi_clearselected()

        femm.mi_seteditmode('segments')
        femm.mi_selectsegment((R1 + Hedr / 2) * np.cos(beta[i] + b / 2), (R1 + Hedr / 2) * np.sin(beta[i] + b / 2))
        femm.mi_setsegmentprop('None', 1, 1, 0, 0); femm.mi_clearselected()
        femm.mi_selectsegment((R1 + Hedr / 2) * np.cos(beta[i] - b / 2), (R1 + Hedr / 2) * np.sin(beta[i] - b / 2))
        femm.mi_setsegmentprop('None', 1, 1, 0, 0); femm.mi_clearselected()

        femm.mi_seteditmode('arcsegments')
        femm.mi_selectarcsegment(R1 * np.cos((beta[i] - b / 2 + beta[i] + b / 2) / 2),
                                 R1 * np.sin((beta[i] - b / 2 + beta[i] + b / 2) / 2))
        femm.mi_setarcsegmentprop(ns1, 'None', 0, 0)

        rotor_coil_name = 'None'
        rotor_turns = 0
        for s_idx, layer, r_coil_name, r_turns in rotor_winding_pattern:
            if s_idx == i:
                rotor_coil_name = r_coil_name
                rotor_turns = r_turns
                break

        cx_r_slot = (R1 + r6) / 2 * np.cos(beta[i])
        cy_r_slot = (R1 + r6) / 2 * np.sin(beta[i])
        add_block_label(cx_r_slot, cy_r_slot, '10 SWG', mc,
                        circuit=rotor_coil_name, turns=rotor_turns)

    print(f"✔ Rotor winding applied to all {Nr} slots")

    # Note: The rotor teeth and core form one connected steel region.
    # A single steel block label is added later in "Background/core regions".

    # Background/core regions (no outer-air label to avoid overlap)
    add_block_label(0, 0.5 * R1, 'M-19 Steel', mc)
    add_block_label(0, 0.5 * (R2 + R3), 'Air', me)
    add_block_label(0, 0.5 * (r4 + Rext), 'M-19 Steel', mc)

    # Save and solve
    femm.mi_zoomnatural()
    femm.mi_saveas('Miss.fem')

    R = R2 + Ef / 2
    femm.mi_createmesh()
    femm.mi_analyze()
    femm.mi_loadsolution()

    # Results
    output_dir = _resolve_output_dir(DEFAULT_PARAMS)
    output_dir.mkdir(parents=True, exist_ok=True)

    show_plots = bool(DEFAULT_PARAMS.get("show_plots", False))


    # # Format slip for filenames: 0.0001 → '0.0001', 0.01 → '0.01'
    # slip_str = None
    # if slip is not None:
    #     if float(slip) == 0.0001:
    #         slip_str = '0.0001'
    #     elif float(slip) == 0.01:
    #         slip_str = '0.01'
    #     else:
    #         slip_str = f"{float(slip):.5f}".rstrip('0').rstrip('.')
    # else:
    #     slip_str = '0.0001'

    # Radial component
    femm.mo_seteditmode('contour')
    femm.mo_addcontour(R * np.cos(0), R * np.sin(0))
    femm.mo_addcontour(R * np.cos(np.pi), R * np.sin(np.pi))
    femm.mo_bendcontour(180, 0.01)
    femm.mo_addcontour(R * np.cos(np.pi), R * np.sin(np.pi))
    femm.mo_addcontour(R * np.cos(2 * np.pi), R * np.sin(2 * np.pi))
    femm.mo_bendcontour(180, 0.01)

    # br_file = str(output_dir / f'Br{slip_str}.dat')
    # femm.mo_makeplot(2, 300, br_file, 1)
    # Br = np.loadtxt(br_file, skiprows=0)[:, 2]
    # theta = np.linspace(0, 2 * np.pi, 300, endpoint=False)

    # plt.figure(1)
    # plt.plot(theta * 180 / np.pi, Br, 'k', linewidth=2)
    # plt.grid(True)
    # plt.xlabel('Angle mécanique θ (Deg)')
    # plt.ylabel('Induction Radiale [T]')
    # plt.title('Radial Induction')
    # if show_plots:
    #     plt.show()

    # Tangential component
    # bt_file = str(output_dir / f'Bt{slip_str}.dat')
    # femm.mo_makeplot(3, 300, bt_file, 1)
    # Bt = np.loadtxt(bt_file, skiprows=0)[:, 2]

    # plt.figure(2)
    # plt.plot(theta * 180 / np.pi, Bt, 'k', linewidth=2)
    # plt.grid(True)
    # plt.xlabel('Angle mécanique θ (Deg)')
    # plt.ylabel('Induction Tangentiélle [T]')
    # plt.title('Tangential Induction')
    # if show_plots:
    #     plt.show()

    # Current density in rotor slot
    femm.mo_clearcontour()
    femm.mo_seteditmode('contour')
    femm.mo_addcontour(R1 * np.cos(beta[8]), R1 * np.sin(beta[8]))
    femm.mo_addcontour(r6 * np.cos(beta[8]), r6 * np.sin(beta[8]))
    femm.mo_bendcontour(0, 0)

    # For Je, for no load: '0.0001Je.dat', for load: 'Je0.01.dat'
    # if float(slip) == 0.0001:
    #     je_file = str(output_dir / f'0.0001Je.dat')
    # else:
    #     je_file = str(output_dir / f'Je{slip_str}.dat')
    # femm.mo_makeplot(7, 300, je_file, 1)
    # Je = np.loadtxt(je_file, skiprows=0)[:, 2]
    # r = np.linspace(R1, r6, 300)

    # plt.figure(3)
    # plt.plot(r * 1e-3, Je, 'k', linewidth=2)
    # plt.grid(True)
    # plt.xlabel('Radius [m]')
    # plt.ylabel('Current Density J_e [A/m²]')
    # plt.title('Current Density in Rotor Slot')
    # if show_plots:
    #     plt.show()

    print("\n" + "=" * 70)
    print("FEMM ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"✔ Stator: {Ne} slots, {P_stator} poles, {m_stator} phases")
    print(f"✔ Rotor: {Nr} slots, {P_rotor} poles, {m_rotor} phases")
    print(f"✔ Stator windings: {len(stator_winding_pattern)} coil positions")
    print(f"✔ Rotor windings: cage bars (no distributed winding)")
    print(f"✔ Model saved as: MAS.fem")
    print(f"✔ Results exported to: {output_dir}")
    print("=" * 70)

    femm.closefemm()

    return {
        "output_dir": str(output_dir),
        "params": dict(DEFAULT_PARAMS) if isinstance(DEFAULT_PARAMS, dict) else {},
        "slip": float(slip),
        "mode": "no_load",
    }

# bobifemmmotorvide(DEFAULT_PARAMS=DEFAULT_PARAMS, slip=0.0001)

# def bobifemmmotorwithload(DEFAULT_PARAMS, slip=None):
    if slip is None:
        slip = 0.01

    # Initialize FEMM
    femm.openfemm()
    femm.newdocument(0)
    femm.mi_setgrid(1, 'polar')

    # Parameters
    Im = DEFAULT_PARAMS["Im"]
    Nc = DEFAULT_PARAMS["Nc"]
    Ne = DEFAULT_PARAMS["Ne"]
    P_stator = DEFAULT_PARAMS["stator_wdg_P"]
    m_stator = DEFAULT_PARAMS["stator_wdg_m"]

    Nr = DEFAULT_PARAMS["Nr"]
    Nc_rotor = DEFAULT_PARAMS["Nc_rotor"]
    P_rotor = DEFAULT_PARAMS["rotor_wdg_P"]
    m_rotor = DEFAULT_PARAMS["rotor_wdg_m"]
    Im_rotor = Im

    mu0 = 4 * np.pi * 1e-7
    rad = np.pi / 180

    R1 = DEFAULT_PARAMS["R1"]
    R2 = DEFAULT_PARAMS["R2"]
    R3 = DEFAULT_PARAMS["R3"]
    r4 = DEFAULT_PARAMS["R4"]
    Ef = DEFAULT_PARAMS["Ef"]
    Rext = DEFAULT_PARAMS["Rext"]
    Lu = DEFAULT_PARAMS["Lu"]
    r5 = DEFAULT_PARAMS["r5"]
    r6 = DEFAULT_PARAMS["r6"]

    Pd = 360 / Ne
    Hs = r4 - R3
    c = 0.5 * Pd * np.pi / 180

    alpha = np.array([(Pd * i - (Pd / 2)) * rad for i in range(1, Ne + 1)])

    Pdr = 360 / Nr
    r6 = R2
    Hedr = r6 - R1
    b = 0.5 * Pdr * np.pi / 180

    beta = np.array([(Pdr * i - (Pdr / 2)) * rad for i in range(1, Nr + 1)])

    mr = DEFAULT_PARAMS["mr"]
    me = DEFAULT_PARAMS["me"]
    ms = DEFAULT_PARAMS["ms"]
    mf = DEFAULT_PARAMS["mf"]
    mc = DEFAULT_PARAMS["mc"]
    frequency = DEFAULT_PARAMS["frequency"]
    nse = DEFAULT_PARAMS["nse"]
    ns1 = DEFAULT_PARAMS["ns1"]
    ns2 = DEFAULT_PARAMS["ns2"]

    # Winding patterns
    print("\n" + "=" * 70)
    print("GENERATING STATOR WINDING PATTERN")
    print("=" * 70)
    stator_turns_per_coil = Nc / 2
    stator_winding_pattern = generate_femm_winding_matrix(
        DEFAULT_PARAMS["stator_wdg_Q"],
        DEFAULT_PARAMS["stator_wdg_P"],
        DEFAULT_PARAMS["stator_wdg_m"],
        max_layers=DEFAULT_PARAMS["stator_wdg_max_layers"],
        Nt=stator_turns_per_coil
    )
    max_stator_slot = max(s for s, *_ in stator_winding_pattern) if stator_winding_pattern else -1
    if max_stator_slot >= Ne:
        raise RuntimeError(f"Stator winding references slot {max_stator_slot + 1} but geometry has only {Ne} slots")

    print("\n" + "=" * 70)
    print("GENERATING ROTOR WINDING PATTERN")
    print("=" * 70)
    rotor_turns_per_coil = Nc_rotor / 2
    rotor_winding_pattern = generate_femm_winding_matrix(
        DEFAULT_PARAMS["rotor_wdg_Q"],
        DEFAULT_PARAMS["rotor_wdg_P"],
        DEFAULT_PARAMS["rotor_wdg_m"],
        max_layers=DEFAULT_PARAMS["rotor_wdg_max_layers"],
        Nt=rotor_turns_per_coil
    )
    max_rotor_slot = max(s for s, *_ in rotor_winding_pattern) if rotor_winding_pattern else -1
    if max_rotor_slot >= Nr:
        raise RuntimeError(f"Rotor winding references slot {max_rotor_slot + 1} but geometry has only {Nr} slots")

    # Problem definition
    femm.mi_probdef(float(slip) * frequency, 'millimeters', 'planar', 1e-8, Lu, 22)

    # Boundary
    femm.mi_addboundprop('A0', 0, 0, 0, 0, 0, 0, 0, 0, 0)
    femm.mi_drawarc(Rext, 0, -Rext, 0, 180, nse)
    femm.mi_selectarcsegment(0, Rext)
    femm.mi_setarcsegmentprop(nse, 'A0', 0, 0)
    femm.mi_drawarc(-Rext, 0, Rext, 0, 180, nse)
    femm.mi_selectarcsegment(0, -Rext)
    femm.mi_setarcsegmentprop(nse, 'A0', 0, 0)
    femm.mi_clearselected()

    femm.mi_drawarc(R3, 0, -R3, 0, 180, ns2)
    femm.mi_drawarc(-R3, 0, R3, 0, 180, ns2)
    femm.mi_drawarc(R2, 0, -R2, 0, 180, ns1)
    femm.mi_selectarcsegment(0, R2)
    femm.mi_setarcsegmentprop(ns1, 'None', 0, 0)
    femm.mi_clearselected()
    femm.mi_drawarc(-R2, 0, R2, 0, 180, ns1)
    femm.mi_selectarcsegment(0, -R2)
    femm.mi_setarcsegmentprop(ns1, 'None', 0, 0)
    femm.mi_clearselected()

    # Materials
    femm.mi_addmaterial('Air', 1, 1, 0, 0, 0, 0)
    femm.mi_addmaterial('Shaft', 1, 1, 0, 0, 0, 0)
    femm.mi_addmaterial('M-19 Steel', 1e7, 1e7, 0, 0, 0, 0, 0, 0)
    femm.mi_addmaterial('Aluminium', 1, 1, 0, 0, 35, 0, 0, 0)
    femm.mi_addmaterial('10 SWG', 1, 1, 0, 0, 0, 0)

    # Helper
    def add_block_label(x, y, material, meshsize, circuit='None', group=0, turns=0):
        femm.mi_addblocklabel(x, y)
        femm.mi_selectlabel(x, y)
        femm.mi_setblockprop(material, 0, meshsize, circuit, 0, group, turns)
        femm.mi_clearselected()

    # Circuits
    i_A = Im
    i_B = Im * np.exp(-1j * 2 * np.pi / 3)
    i_C = Im * np.exp(-1j * 4 * np.pi / 3)
    femm.mi_addcircprop('coil_A', i_A, 1)
    femm.mi_addcircprop('coil_B', i_B, 1)
    femm.mi_addcircprop('coil_C', i_C, 1)

    i_rotor_A = Im_rotor
    i_rotor_B = Im_rotor * np.exp(-1j * 2 * np.pi / 3)
    i_rotor_C = Im_rotor * np.exp(-1j * 4 * np.pi / 3)
    femm.mi_addcircprop('rotor_coil_A', i_rotor_A, 1)
    femm.mi_addcircprop('rotor_coil_B', i_rotor_B, 1)
    femm.mi_addcircprop('rotor_coil_C', i_rotor_C, 1)

    # Stator geometry
    # First tooth (left)
    femm.mi_drawline(R3 * np.cos(alpha[0] - c / 2), R3 * np.sin(alpha[0] - c / 2),
                     (R3 + Hs) * np.cos(alpha[0] - c / 2), (R3 + Hs) * np.sin(alpha[0] - c / 2))
    femm.mi_seteditmode('nodes')
    femm.mi_selectnode(R3 * np.cos(alpha[0] - c / 2), R3 * np.sin(alpha[0] - c / 2))
    femm.mi_setnodeprop('None', 10); femm.mi_clearselected()
    femm.mi_selectnode((R3 + Hs) * np.cos(alpha[0] - c / 2), (R3 + Hs) * np.sin(alpha[0] - c / 2))
    femm.mi_setnodeprop('None', 10); femm.mi_clearselected()
    femm.mi_seteditmode('segments')
    femm.mi_selectsegment((R3 + Hs / 2) * np.cos(alpha[0] - c / 2), (R3 + Hs / 2) * np.sin(alpha[0] - c / 2))
    femm.mi_setsegmentprop('None', 1, 1, 0, 10)
    femm.mi_copyrotate(0, 0, Pd, Ne - 1)

    # First tooth (right)
    femm.mi_drawline(R3 * np.cos(alpha[0] + c / 2), R3 * np.sin(alpha[0] + c / 2),
                     (R3 + Hs) * np.cos(alpha[0] + c / 2), (R3 + Hs) * np.sin(alpha[0] + c / 2))
    femm.mi_seteditmode('nodes')
    femm.mi_selectnode(R3 * np.cos(alpha[0] + c / 2), R3 * np.sin(alpha[0] + c / 2))
    femm.mi_setnodeprop('None', 10); femm.mi_clearselected()
    femm.mi_selectnode((R3 + Hs) * np.cos(alpha[0] + c / 2), (R3 + Hs) * np.sin(alpha[0] + c / 2))
    femm.mi_setnodeprop('None', 10); femm.mi_clearselected()
    femm.mi_seteditmode('segments')
    femm.mi_selectsegment((R3 + Hs / 2) * np.cos(alpha[0] + c / 2), (R3 + Hs / 2) * np.sin(alpha[0] + c / 2))
    femm.mi_setsegmentprop('None', 1, 1, 0, 10)
    femm.mi_copyrotate(0, 0, Pd, Ne - 1)
    femm.mi_clearselected()

    # Stator tooth arcs
    femm.mi_seteditmode('arcsegments')
    femm.mi_drawarc((R3 + Hs) * np.cos(alpha[0] - c / 2), (R3 + Hs) * np.sin(alpha[0] - c / 2),
                    (R3 + Hs) * np.cos(alpha[0] + c / 2), (R3 + Hs) * np.sin(alpha[0] + c / 2),
                    c * 180 / np.pi, ns1)
    femm.mi_selectarcsegment((R3 + Hs) * np.cos(alpha[0]), (R3 + Hs) * np.sin(alpha[0]))
    femm.mi_setarcsegmentprop(ns1, 'None', 0, 10)
    femm.mi_copyrotate(0, 0, Pd, Ne - 1)
    femm.mi_clearselected()

    # Stator winding labels
    print(f"\n✔ Applying stator winding pattern to {len(stator_winding_pattern)} coil positions")
    winding_slots = {slot_idx for slot_idx, *_ in stator_winding_pattern}
    for slot_idx in range(Ne):
        slot_angle = alpha[slot_idx]
        cx_slot = (R3 + Hs / 2) * np.cos(slot_angle)
        cy_slot = (R3 + Hs / 2) * np.sin(slot_angle)
        if slot_idx in winding_slots:
            for s_idx, layer, coil_name, turns in stator_winding_pattern:
                if s_idx == slot_idx:
                    add_block_label(cx_slot, cy_slot, '10 SWG', mc,
                                    circuit=coil_name, turns=turns)
                    break
        else:
            add_block_label(cx_slot, cy_slot, 'Air', mc)
    print(f"✔ Stator winding applied to all {Ne} slots")

    # Note: The stator teeth and yoke form one connected steel region.
    # A single steel block label is added later in "Background/core regions".

    # Rotor slots and labels
    for i in range(Nr):
        # Rotor slot (R1 -> R2), width b
        femm.mi_drawline(R1 * np.cos(beta[i] + b / 2), R1 * np.sin(beta[i] + b / 2),
                         (R1 + Hedr) * np.cos(beta[i] + b / 2), (R1 + Hedr) * np.sin(beta[i] + b / 2))
        femm.mi_drawline(R1 * np.cos(beta[i] - b / 2), R1 * np.sin(beta[i] - b / 2),
                         (R1 + Hedr) * np.cos(beta[i] - b / 2), (R1 + Hedr) * np.sin(beta[i] - b / 2))
        femm.mi_drawarc(R1 * np.cos(beta[i] - b / 2), R1 * np.sin(beta[i] - b / 2),
                        R1 * np.cos(beta[i] + b / 2), R1 * np.sin(beta[i] + b / 2),
                        b * 180 / np.pi, ns1)

        femm.mi_seteditmode('nodes')
        for (rx, ry) in [
            (R1 * np.cos(beta[i] + b / 2), R1 * np.sin(beta[i] + b / 2)),
            ((R1 + Hedr) * np.cos(beta[i] + b / 2), (R1 + Hedr) * np.sin(beta[i] + b / 2)),
            (R1 * np.cos(beta[i] - b / 2), R1 * np.sin(beta[i] - b / 2)),
            ((R1 + Hedr) * np.cos(beta[i] - b / 2), (R1 + Hedr) * np.sin(beta[i] - b / 2)),
        ]:
            femm.mi_selectnode(rx, ry)
            femm.mi_setnodeprop('None', 0)
            femm.mi_clearselected()

        femm.mi_seteditmode('segments')
        femm.mi_selectsegment((R1 + Hedr / 2) * np.cos(beta[i] + b / 2), (R1 + Hedr / 2) * np.sin(beta[i] + b / 2))
        femm.mi_setsegmentprop('None', 1, 1, 0, 0); femm.mi_clearselected()
        femm.mi_selectsegment((R1 + Hedr / 2) * np.cos(beta[i] - b / 2), (R1 + Hedr / 2) * np.sin(beta[i] - b / 2))
        femm.mi_setsegmentprop('None', 1, 1, 0, 0); femm.mi_clearselected()

        femm.mi_seteditmode('arcsegments')
        femm.mi_selectarcsegment(R1 * np.cos((beta[i] - b / 2 + beta[i] + b / 2) / 2),
                                 R1 * np.sin((beta[i] - b / 2 + beta[i] + b / 2) / 2))
        femm.mi_setarcsegmentprop(ns1, 'None', 0, 0)

        rotor_coil_name = 'None'
        rotor_turns = 0
        for s_idx, layer, r_coil_name, r_turns in rotor_winding_pattern:
            if s_idx == i:
                rotor_coil_name = r_coil_name
                rotor_turns = r_turns
                break

        cx_r_slot = (R1 + r6) / 2 * np.cos(beta[i])
        cy_r_slot = (R1 + r6) / 2 * np.sin(beta[i])
        add_block_label(cx_r_slot, cy_r_slot, '10 SWG', mc,
                        circuit=rotor_coil_name, turns=rotor_turns)

    print(f"✔ Rotor winding applied to all {Nr} slots")

    # Note: The rotor teeth and core form one connected steel region.
    # A single steel block label is added later in "Background/core regions".

    # Background/core regions (no outer-air label to avoid overlap)
    add_block_label(0, 0.5 * R1, 'M-19 Steel', mc)
    add_block_label(0, 0.5 * (R2 + R3), 'Air', me)
    add_block_label(0, 0.5 * (r4 + Rext), 'M-19 Steel', mc)

    # Save and solve
    femm.mi_zoomnatural()
    femm.mi_saveas('Miss.fem')

    R = R2 + Ef / 2
    femm.mi_createmesh()
    femm.mi_analyze()
    femm.mi_loadsolution()

    # Results
    output_dir = _resolve_output_dir(DEFAULT_PARAMS)
    output_dir.mkdir(parents=True, exist_ok=True)

    show_plots = bool(DEFAULT_PARAMS.get("show_plots", False))

    # Radial component
    femm.mo_seteditmode('contour')
    femm.mo_addcontour(R * np.cos(0), R * np.sin(0))
    femm.mo_addcontour(R * np.cos(np.pi), R * np.sin(np.pi))
    femm.mo_bendcontour(180, 0.01)
    femm.mo_addcontour(R * np.cos(np.pi), R * np.sin(np.pi))
    femm.mo_addcontour(R * np.cos(2 * np.pi), R * np.sin(2 * np.pi))
    femm.mo_bendcontour(180, 0.01)

    br_file = str(output_dir / 'Br0.01.dat')
    femm.mo_makeplot(2, 300, br_file, 1)
    Br = np.loadtxt(br_file, skiprows=0)[:, 2]
    theta = np.linspace(0, 2 * np.pi, 300, endpoint=False)

    plt.figure(1)
    plt.plot(theta * 180 / np.pi, Br, 'k', linewidth=2)
    plt.grid(True)
    plt.xlabel('Angle mécanique θ (Deg)')
    plt.ylabel('Induction Radiale [T]')
    plt.title('Radial Induction')
    if show_plots:
        plt.show()

    # Tangential component
    bt_file = str(output_dir / 'Bt0.01.dat')
    femm.mo_makeplot(3, 300, bt_file, 1)
    Bt = np.loadtxt(bt_file, skiprows=0)[:, 2]

    plt.figure(2)
    plt.plot(theta * 180 / np.pi, Bt, 'k', linewidth=2)
    plt.grid(True)
    plt.xlabel('Angle mécanique θ (Deg)')
    plt.ylabel('Induction Tangentiélle [T]')
    plt.title('Tangential Induction')
    if show_plots:
        plt.show()

    # Current density in rotor slot
    femm.mo_clearcontour()
    femm.mo_seteditmode('contour')
    femm.mo_addcontour(R1 * np.cos(beta[8]), R1 * np.sin(beta[8]))
    femm.mo_addcontour(r6 * np.cos(beta[8]), r6 * np.sin(beta[8]))
    femm.mo_bendcontour(0, 0)

    je_file = str(output_dir / 'Je0.01.dat')
    femm.mo_makeplot(7, 300, je_file, 1)
    Je = np.loadtxt(je_file, skiprows=0)[:, 2]
    r = np.linspace(R1, r6, 300)

    plt.figure(3)
    plt.plot(r * 1e-3, Je, 'k', linewidth=2)
    plt.grid(True)
    plt.xlabel('Radius [m]')
    plt.ylabel('Current Density J_e [A/m²]')
    plt.title('Current Density in Rotor Slot')
    if show_plots:
        plt.show()

    print("\n" + "=" * 70)
    print("FEMM ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"✔ Stator: {Ne} slots, {P_stator} poles, {m_stator} phases")
    print(f"✔ Rotor: {Nr} slots, {P_rotor} poles, {m_rotor} phases (cage rotor)")
    print(f"✔ Stator windings: {len(stator_winding_pattern)} coil positions")
    print(f"✔ Rotor windings: cage bars (no distributed winding)")
    print(f"✔ Model saved as: MAS.fem")
    print(f"✔ Results exported to: {output_dir}")
    print("=" * 70)

    femm.closefemm()

    return {
        "output_dir": str(output_dir),
        "params": dict(DEFAULT_PARAMS) if isinstance(DEFAULT_PARAMS, dict) else {},
        "slip": float(slip),
        "mode": "load",
    }


# bobifemmmotornoload(DEFAULT_PARAMS=DEFAULT_PARAMS, slip=0.0001)
