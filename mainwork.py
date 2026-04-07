from __future__ import annotations

import math
import random
import statistics
import time
import tkinter as tk
from dataclasses import dataclass
from typing import List, Optional, Tuple

Player = str


def other_player(player: Player) -> Player:
    return "computer" if player == "human" else "human"


@dataclass(frozen=True)
class Move:
    kind: str
    value: Optional[int] = None

    def label(self) -> str:
        if self.kind == "take":
            return f"Take {self.value}"
        if self.kind == "split2":
            return "Split 2 → 1,1 (+1 to opponent)"
        if self.kind == "split4":
            return "Split 4 → 2,2 (-1 from opponent)"
        return self.kind


@dataclass(frozen=True)
class GameState:
    counts: Tuple[int, int, int, int]
    human_score: int = 0
    computer_score: int = 0
    current_player: Player = "human"

    def is_terminal(self) -> bool:
        return sum(self.counts) == 0

    def winner(self) -> str:
        if self.human_score > self.computer_score:
            return "human"
        if self.computer_score > self.human_score:
            return "computer"
        return "draw"

    def as_number_list(self) -> List[int]:
        c1, c2, c3, c4 = self.counts
        return [1] * c1 + [2] * c2 + [3] * c3 + [4] * c4


@dataclass
class SearchStats:
    nodes_generated: int = 0
    nodes_evaluated: int = 0


def make_random_state(
    length: int, starter: Player, seed: Optional[int] = None
) -> GameState:
    rnd = random.Random(seed)
    values = [rnd.randint(1, 4) for _ in range(length)]
    counts = (values.count(1), values.count(2), values.count(3), values.count(4))
    return GameState(
        counts=counts, human_score=0, computer_score=0, current_player=starter
    )


def legal_moves(state: GameState) -> List[Move]:
    c1, c2, c3, c4 = state.counts
    moves: List[Move] = []
    if c1 > 0:
        moves.append(Move("take", 1))
    if c2 > 0:
        moves.append(Move("take", 2))
        moves.append(Move("split2"))
    if c3 > 0:
        moves.append(Move("take", 3))
    if c4 > 0:
        moves.append(Move("take", 4))
        moves.append(Move("split4"))
    return moves


def apply_move(state: GameState, move: Move) -> GameState:
    c = list(state.counts)
    hs = state.human_score
    cs = state.computer_score
    player = state.current_player

    if move.kind == "take":
        assert move.value in (1, 2, 3, 4)
        c[move.value - 1] -= 1
        if player == "human":
            hs += move.value
        else:
            cs += move.value

    elif move.kind == "split2":

        c[1] -= 1
        c[0] += 2
        if player == "human":
            cs += 1
        else:
            hs += 1

    elif move.kind == "split4":

        c[3] -= 1
        c[1] += 2
        if player == "human":
            cs -= 1
        else:
            hs -= 1

    else:
        raise ValueError("Unknown move kind")

    return GameState(
        counts=tuple(c),
        human_score=hs,
        computer_score=cs,
        current_player=other_player(player),
    )


def expanded_values_desc(state: GameState) -> List[int]:
    values: List[int] = []
    c1, c2, c3, c4 = state.counts
    values.extend([4] * c4)
    values.extend([3] * c3)
    values.extend([2] * c2)
    values.extend([1] * c1)
    return values


def greedy_take_projection(state: GameState) -> float:
    values = expanded_values_desc(state)
    turn = state.current_player
    diff = 0.0

    for v in values:
        if turn == "computer":
            diff += v
        else:
            diff -= v
        turn = other_player(turn)

    return diff


def tactical_bonus(state: GameState) -> float:
    _, c2, _, c4 = state.counts
    base = 0.25 * c4 - 0.08 * c2
    if state.current_player == "computer":
        return base + 0.20
    return -base - 0.20


def heuristic(state: GameState) -> float:
    score_diff = state.computer_score - state.human_score
    projected = greedy_take_projection(state)
    return score_diff + 0.9 * projected + tactical_bonus(state)


def immediate_swing(move: Move) -> int:
    if move.kind == "take":
        return int(move.value or 0)
    if move.kind == "split2":
        return -1
    if move.kind == "split4":
        return 1
    return 0


def ordered_moves(state: GameState) -> List[Move]:
    moves = legal_moves(state)
    reverse = state.current_player == "computer"
    return sorted(moves, key=immediate_swing, reverse=reverse)


def minimax(
    state: GameState, depth: int, stats: SearchStats
) -> Tuple[float, Optional[Move]]:
    if depth == 0 or state.is_terminal():
        stats.nodes_evaluated += 1
        return heuristic(state), None

    if state.current_player == "computer":
        best_value = float("-inf")
        best_move: Optional[Move] = None
        for move in ordered_moves(state):
            child = apply_move(state, move)
            stats.nodes_generated += 1
            value, _ = minimax(child, depth - 1, stats)
            if value > best_value:
                best_value = value
                best_move = move
        return best_value, best_move

    best_value = float("inf")
    best_move = None
    for move in ordered_moves(state):
        child = apply_move(state, move)
        stats.nodes_generated += 1
        value, _ = minimax(child, depth - 1, stats)
        if value < best_value:
            best_value = value
            best_move = move
    return best_value, best_move


def alpha_beta(
    state: GameState,
    depth: int,
    alpha: float,
    beta: float,
    stats: SearchStats,
) -> Tuple[float, Optional[Move]]:
    if depth == 0 or state.is_terminal():
        stats.nodes_evaluated += 1
        return heuristic(state), None

    if state.current_player == "computer":
        value = float("-inf")
        best_move: Optional[Move] = None
        for move in ordered_moves(state):
            child = apply_move(state, move)
            stats.nodes_generated += 1
            score, _ = alpha_beta(child, depth - 1, alpha, beta, stats)
            if score > value:
                value = score
                best_move = move
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value, best_move

    value = float("inf")
    best_move = None
    for move in ordered_moves(state):
        child = apply_move(state, move)
        stats.nodes_generated += 1
        score, _ = alpha_beta(child, depth - 1, alpha, beta, stats)
        if score < value:
            value = score
            best_move = move
        beta = min(beta, value)
        if alpha >= beta:
            break
    return value, best_move


def choose_computer_move(
    state: GameState, algorithm: str, depth: int
) -> Tuple[Move, float, SearchStats, float]:
    stats = SearchStats()
    start = time.perf_counter()

    if algorithm == "minimax":
        value, move = minimax(state, depth, stats)
    else:
        value, move = alpha_beta(state, depth, float("-inf"), float("inf"), stats)

    elapsed = time.perf_counter() - start
    if move is None:
        raise RuntimeError("Computer found no move in a non-terminal state.")
    return move, value, stats, elapsed


def simulated_human_move(state: GameState) -> Move:
    best_move: Optional[Move] = None
    best_value = float("-inf")

    for move in legal_moves(state):
        child = apply_move(state, move)
        value = -heuristic(child)

        immediate = (child.human_score - state.human_score) - (
            child.computer_score - state.computer_score
        )
        value += 0.4 * immediate

        if value > best_value:
            best_value = value
            best_move = move

    if best_move is None:
        raise RuntimeError("No simulated human move found.")
    return best_move


def play_automatic_game(
    algorithm: str, depth: int, seed: int, starter: Player = "computer"
) -> dict:
    rnd = random.Random(seed)
    length = rnd.randint(15, 20)
    state = make_random_state(length=length, starter=starter, seed=seed)

    total_generated = 0
    total_evaluated = 0
    move_times_ms: List[float] = []

    while not state.is_terminal():
        if state.current_player == "computer":
            move, _, stats, elapsed = choose_computer_move(state, algorithm, depth)
            total_generated += stats.nodes_generated
            total_evaluated += stats.nodes_evaluated
            move_times_ms.append(elapsed * 1000.0)
            state = apply_move(state, move)
        else:
            move = simulated_human_move(state)
            state = apply_move(state, move)

    return {
        "winner": state.winner(),
        "human_score": state.human_score,
        "computer_score": state.computer_score,
        "nodes_generated": total_generated,
        "nodes_evaluated": total_evaluated,
        "avg_move_time_ms": statistics.mean(move_times_ms) if move_times_ms else 0.0,
    }


def run_experiments(algorithm: str, games: int, depth: int) -> Tuple[List[dict], dict]:
    results = [
        play_automatic_game(algorithm, depth, seed=i + 1, starter="computer")
        for i in range(games)
    ]
    summary = {
        "computer_wins": sum(1 for r in results if r["winner"] == "computer"),
        "human_wins": sum(1 for r in results if r["winner"] == "human"),
        "draws": sum(1 for r in results if r["winner"] == "draw"),
        "avg_generated": statistics.mean(r["nodes_generated"] for r in results),
        "avg_evaluated": statistics.mean(r["nodes_evaluated"] for r in results),
        "avg_time_ms": statistics.mean(r["avg_move_time_ms"] for r in results),
    }
    return results, summary


BG = "#0b1021"
PANEL = "#10172d"
PANEL_2 = "#16213e"
ACCENT = "#6dd3ff"
ACCENT_2 = "#89f7fe"
ACCENT_3 = "#57a0ff"
TEXT = "#f1f5ff"
MUTED = "#94a3b8"
GOOD = "#7CFFB2"
BAD = "#ff8c8c"
EDGE = "#2b4c7e"
GLOW = "#274690"


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease_in_out(t: float) -> float:
    return 3 * t * t - 2 * t * t * t


class NumberGameApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("AI Game: Number Graph")
        self.geometry("1280x820")
        self.minsize(1100, 760)
        self.configure(bg=BG)

        self.current_screen = "menu"

        self.length_var = tk.IntVar(value=15)
        self.depth_var = tk.IntVar(value=5)
        self.seed_var = tk.StringVar(value="")
        self.starter_var = tk.StringVar(value="human")
        self.algorithm_var = tk.StringVar(value="alphabeta")

        self.state: Optional[GameState] = None
        self.selected_index: Optional[int] = None
        self.current_nodes: List[dict] = []
        self.animating = False
        self.ai_busy = False
        self.move_phase = 0.0

        self.total_nodes_generated = 0
        self.total_nodes_evaluated = 0
        self.computer_move_times: List[float] = []

        self.status_var = tk.StringVar(value="Welcome.")
        self.score_var = tk.StringVar(value="Human 0  |  Computer 0")
        self.info_var = tk.StringVar(
            value="Nodes generated: 0   Nodes evaluated: 0   Avg AI move: 0.00 ms"
        )

        self._build_ui()
        self.after(30, self._animation_loop)
        self.bind("<Escape>", lambda e: self.show_screen("menu"))

    def _build_ui(self) -> None:
        self.root_frame = tk.Frame(self, bg=BG)
        self.root_frame.pack(fill="both", expand=True)

        self.menu_frame = tk.Frame(self.root_frame, bg=BG)
        self.settings_frame = tk.Frame(self.root_frame, bg=BG)
        self.game_frame = tk.Frame(self.root_frame, bg=BG)

        for f in (self.menu_frame, self.settings_frame, self.game_frame):
            f.place(relx=0, rely=0, relwidth=1, relheight=1)

        self._build_menu()
        self._build_settings()
        self._build_game()

        self.show_screen("menu")

    def _make_button(self, parent, text, command, width=18, height=2, big=False):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=PANEL_2,
            fg=TEXT,
            activebackground=ACCENT_3,
            activeforeground=TEXT,
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Segoe UI", 18 if big else 12, "bold"),
            width=width,
            height=height,
        )

    def _build_menu(self) -> None:
        self.menu_canvas = tk.Canvas(self.menu_frame, bg=BG, highlightthickness=0)
        self.menu_canvas.pack(fill="both", expand=True)

        title = tk.Label(
            self.menu_frame,
            text="AI Number Graph",
            font=("Segoe UI", 34, "bold"),
            bg=BG,
            fg=TEXT,
        )
        subtitle = tk.Label(
            self.menu_frame,
            text="Search-based game • Minimax • Alpha-Beta • Animated graph playfield",
            font=("Segoe UI", 14),
            bg=BG,
            fg=MUTED,
        )
        play_btn = self._make_button(
            self.menu_frame, "Play", self.start_game_from_menu, big=True
        )
        settings_btn = self._make_button(
            self.menu_frame, "Settings", lambda: self.show_screen("settings"), big=True
        )
        quit_btn = self._make_button(self.menu_frame, "Quit", self.destroy, big=True)

        self.menu_canvas.create_window(640, 130, window=title, tags="menu_widget")
        self.menu_canvas.create_window(640, 180, window=subtitle, tags="menu_widget")
        self.menu_canvas.create_window(640, 320, window=play_btn, tags="menu_widget")
        self.menu_canvas.create_window(
            640, 430, window=settings_btn, tags="menu_widget"
        )
        self.menu_canvas.create_window(640, 540, window=quit_btn, tags="menu_widget")

        self.menu_particles = []
        rnd = random.Random(123)
        for _ in range(26):
            self.menu_particles.append(
                {
                    "x": rnd.uniform(80, 1200),
                    "y": rnd.uniform(80, 700),
                    "vx": rnd.uniform(-0.5, 0.5),
                    "vy": rnd.uniform(-0.35, 0.35),
                    "r": rnd.uniform(3, 8),
                }
            )

    def _build_settings(self) -> None:
        container = tk.Frame(self.settings_frame, bg=BG)
        container.pack(fill="both", expand=True, padx=50, pady=40)

        title = tk.Label(
            container, text="Settings", font=("Segoe UI", 28, "bold"), bg=BG, fg=TEXT
        )
        title.pack(anchor="w", pady=(0, 20))

        card = tk.Frame(container, bg=PANEL, bd=0)
        card.pack(fill="x", pady=(0, 20))

        for i in range(4):
            card.grid_columnconfigure(i, weight=1)

        def make_label(parent, text):
            return tk.Label(
                parent, text=text, bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")
            )

        def make_entry(parent, width=8, textvariable=None):
            return tk.Entry(
                parent,
                width=width,
                textvariable=textvariable,
                bg="#0f172a",
                fg=TEXT,
                insertbackground=TEXT,
                relief="flat",
                font=("Segoe UI", 12),
            )

        make_label(card, "Length (15..20)").grid(
            row=0, column=0, sticky="w", padx=18, pady=(18, 6)
        )
        tk.Spinbox(
            card,
            from_=15,
            to=20,
            textvariable=self.length_var,
            width=8,
            bg="#0f172a",
            fg=TEXT,
            relief="flat",
            font=("Segoe UI", 12),
        ).grid(row=1, column=0, sticky="w", padx=18, pady=(0, 18))

        make_label(card, "Search depth").grid(
            row=0, column=1, sticky="w", padx=18, pady=(18, 6)
        )
        tk.Spinbox(
            card,
            from_=2,
            to=8,
            textvariable=self.depth_var,
            width=8,
            bg="#0f172a",
            fg=TEXT,
            relief="flat",
            font=("Segoe UI", 12),
        ).grid(row=1, column=1, sticky="w", padx=18, pady=(0, 18))

        make_label(card, "Optional seed").grid(
            row=0, column=2, sticky="w", padx=18, pady=(18, 6)
        )
        make_entry(card, width=10, textvariable=self.seed_var).grid(
            row=1, column=2, sticky="w", padx=18, pady=(0, 18)
        )

        starter_box = tk.Frame(card, bg=PANEL)
        starter_box.grid(row=2, column=0, sticky="w", padx=18, pady=(0, 18))
        make_label(starter_box, "Starter").pack(anchor="w")
        tk.Radiobutton(
            starter_box,
            text="Human",
            variable=self.starter_var,
            value="human",
            bg=PANEL,
            fg=TEXT,
            selectcolor="#0f172a",
            activebackground=PANEL,
            activeforeground=TEXT,
            font=("Segoe UI", 11),
        ).pack(anchor="w")
        tk.Radiobutton(
            starter_box,
            text="Computer",
            variable=self.starter_var,
            value="computer",
            bg=PANEL,
            fg=TEXT,
            selectcolor="#0f172a",
            activebackground=PANEL,
            activeforeground=TEXT,
            font=("Segoe UI", 11),
        ).pack(anchor="w")

        algo_box = tk.Frame(card, bg=PANEL)
        algo_box.grid(row=2, column=1, sticky="w", padx=18, pady=(0, 18))
        make_label(algo_box, "Algorithm").pack(anchor="w")
        tk.Radiobutton(
            algo_box,
            text="Minimax",
            variable=self.algorithm_var,
            value="minimax",
            bg=PANEL,
            fg=TEXT,
            selectcolor="#0f172a",
            activebackground=PANEL,
            activeforeground=TEXT,
            font=("Segoe UI", 11),
        ).pack(anchor="w")
        tk.Radiobutton(
            algo_box,
            text="Alpha-Beta",
            variable=self.algorithm_var,
            value="alphabeta",
            bg=PANEL,
            fg=TEXT,
            selectcolor="#0f172a",
            activebackground=PANEL,
            activeforeground=TEXT,
            font=("Segoe UI", 11),
        ).pack(anchor="w")

        btn_row = tk.Frame(container, bg=BG)
        btn_row.pack(fill="x", pady=(0, 15))
        self._make_button(
            btn_row,
            "Run 10 + 10 experiments",
            self.run_experiments_from_settings,
            width=24,
        ).pack(side="left", padx=(0, 10))
        self._make_button(
            btn_row, "Back to Menu", lambda: self.show_screen("menu"), width=16
        ).pack(side="left")

        self.exp_text = tk.Text(
            container,
            bg="#0a0f1f",
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            font=("Consolas", 11),
            wrap="word",
        )
        self.exp_text.pack(fill="both", expand=True)

    def _build_game(self) -> None:
        top = tk.Frame(self.game_frame, bg=BG)
        top.pack(fill="x", padx=18, pady=(12, 6))

        self._make_button(top, "Menu", lambda: self.show_screen("menu"), width=8).pack(
            side="left", padx=(0, 10)
        )
        self._make_button(top, "New round", self.start_game_from_menu, width=10).pack(
            side="left", padx=(0, 16)
        )

        tk.Label(
            top,
            textvariable=self.score_var,
            font=("Segoe UI", 18, "bold"),
            bg=BG,
            fg=TEXT,
        ).pack(side="left", padx=(10, 25))
        tk.Label(
            top, textvariable=self.info_var, font=("Segoe UI", 11), bg=BG, fg=MUTED
        ).pack(side="left")

        tk.Label(
            self.game_frame,
            textvariable=self.status_var,
            font=("Segoe UI", 12),
            bg=BG,
            fg=ACCENT,
        ).pack(anchor="w", padx=22, pady=(0, 6))

        self.game_canvas = tk.Canvas(
            self.game_frame, bg="#060a16", highlightthickness=0
        )
        self.game_canvas.pack(fill="both", expand=True, padx=18, pady=8)
        self.game_canvas.bind("<Button-1>", self.on_canvas_click)

        bottom = tk.Frame(self.game_frame, bg=BG)
        bottom.pack(fill="x", padx=18, pady=(0, 15))

        self.take_btn = self._make_button(
            bottom, "Take selected", self.human_take, width=16
        )
        self.split2_btn = self._make_button(
            bottom, "Split 2", self.human_split2, width=12
        )
        self.split4_btn = self._make_button(
            bottom, "Split 4", self.human_split4, width=12
        )
        self.take_btn.pack(side="left", padx=(0, 12))
        self.split2_btn.pack(side="left", padx=(0, 12))
        self.split4_btn.pack(side="left", padx=(0, 12))

        right_box = tk.Frame(bottom, bg=BG)
        right_box.pack(side="right", fill="y")

        tk.Label(
            right_box,
            text="Move history",
            bg=BG,
            fg=MUTED,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="e")
        self.history = tk.Text(
            right_box,
            width=54,
            height=8,
            bg="#0a0f1f",
            fg=TEXT,
            relief="flat",
            font=("Consolas", 10),
            wrap="word",
        )
        self.history.pack(anchor="e")

        self.update_action_buttons()

    def show_screen(self, name: str) -> None:
        self.current_screen = name
        for screen_name, frame in [
            ("menu", self.menu_frame),
            ("settings", self.settings_frame),
            ("game", self.game_frame),
        ]:
            if screen_name == name:
                frame.lift()

    def run_experiments_from_settings(self) -> None:
        depth = int(self.depth_var.get())
        self.exp_text.delete("1.0", "end")
        self.exp_text.insert("end", f"=== Automatic experiments ===\n")
        self.exp_text.insert("end", f"Depth: {depth}\n")
        self.exp_text.insert("end", f"Starter fixed as: computer\n")
        self.exp_text.insert(
            "end",
            f"The 'human' side is simulated by a deterministic baseline policy.\n\n",
        )

        for algorithm in ("minimax", "alphabeta"):
            results, summary = run_experiments(
                algorithm=algorithm, games=10, depth=depth
            )
            self.exp_text.insert("end", f"--- {algorithm.upper()} ---\n")
            for i, r in enumerate(results, start=1):
                self.exp_text.insert(
                    "end",
                    f"Game {i:02d}: winner={r['winner']}, "
                    f"score H:{r['human_score']} C:{r['computer_score']}, "
                    f"generated={r['nodes_generated']}, "
                    f"evaluated={r['nodes_evaluated']}, "
                    f"avg_move_time={r['avg_move_time_ms']:.2f} ms\n",
                )
            self.exp_text.insert(
                "end",
                f"Summary: computer_wins={summary['computer_wins']}, "
                f"human_wins={summary['human_wins']}, draws={summary['draws']}, "
                f"avg_generated={summary['avg_generated']:.1f}, "
                f"avg_evaluated={summary['avg_evaluated']:.1f}, "
                f"avg_time={summary['avg_time_ms']:.2f} ms\n\n",
            )

    def start_game_from_menu(self) -> None:
        seed_text = self.seed_var.get().strip()
        seed = int(seed_text) if seed_text else None

        self.state = make_random_state(
            length=int(self.length_var.get()),
            starter=self.starter_var.get(),
            seed=seed,
        )

        self.selected_index = None
        self.current_nodes = []
        self.animating = False
        self.ai_busy = False
        self.move_phase = 0.0

        self.total_nodes_generated = 0
        self.total_nodes_evaluated = 0
        self.computer_move_times.clear()

        self.history.delete("1.0", "end")
        self.history.insert("end", "=== New game ===\n")
        self.history.insert("end", f"Starter: {self.starter_var.get()}\n")
        self.history.insert("end", f"Algorithm: {self.algorithm_var.get()}\n")
        self.history.insert("end", f"Depth: {self.depth_var.get()}\n\n")

        self.show_screen("game")
        self.refresh_game_view(initial=True)

        if self.state and self.state.current_player == "computer":
            self.after(650, self.computer_turn)

    def refresh_game_view(self, initial: bool = False) -> None:
        if self.state is None:
            return

        self.score_var.set(
            f"Human {self.state.human_score}  |  Computer {self.state.computer_score}"
        )
        avg_ai = (
            statistics.mean(self.computer_move_times)
            if self.computer_move_times
            else 0.0
        )
        self.info_var.set(
            f"Nodes generated: {self.total_nodes_generated}   "
            f"Nodes evaluated: {self.total_nodes_evaluated}   "
            f"Avg AI move: {avg_ai:.2f} ms"
        )

        if self.state.is_terminal():
            winner = self.state.winner()
            if winner == "draw":
                self.status_var.set("Draw. Press New round or return to Menu.")
            else:
                self.status_var.set(
                    f"{winner.title()} wins. Press New round or return to Menu."
                )
        else:
            if self.state.current_player == "human":
                self.status_var.set(
                    "Your turn. Click a node, then choose one of the 3 actions."
                )
            else:
                self.status_var.set("Computer is thinking...")

        values = self.state.as_number_list()
        if initial or not self.current_nodes:
            self.current_nodes = self.build_nodes_from_values(values)
            self.draw_game_graph()
        else:
            self.animate_to_values(values)

        self.update_action_buttons()

    def build_nodes_from_values(self, values: List[int]) -> List[dict]:
        w = max(self.game_canvas.winfo_width(), 900)
        h = max(self.game_canvas.winfo_height(), 500)

        n = len(values)
        if n == 0:
            return []

        left = 90
        right = w - 90
        width = max(1, right - left)
        spacing = width / max(1, n - 1) if n > 1 else 0
        amp = min(70, 18 + 2.2 * n)

        nodes = []
        for i, value in enumerate(values):
            x = left + i * spacing if n > 1 else w / 2
            y = h / 2 + amp * math.sin(i * 0.55)
            nodes.append({"value": value, "x": x, "y": y, "tx": x, "ty": y})
        return nodes

    def build_transition_nodes(
        self, old_nodes: List[dict], new_values: List[int]
    ) -> List[dict]:
        targets = self.build_nodes_from_values(new_values)
        old_used = [False] * len(old_nodes)

        spawn_x = self.game_canvas.winfo_width() / 2
        spawn_y = self.game_canvas.winfo_height() / 2

        transition = []

        for target in targets:
            match_idx = None
            for i, old in enumerate(old_nodes):
                if not old_used[i] and old["value"] == target["value"]:
                    match_idx = i
                    break

            if match_idx is not None:
                old_used[match_idx] = True
                ox, oy = old_nodes[match_idx]["x"], old_nodes[match_idx]["y"]
            else:
                ox, oy = spawn_x, spawn_y

            transition.append(
                {
                    "value": target["value"],
                    "x": ox,
                    "y": oy,
                    "tx": target["x"],
                    "ty": target["y"],
                }
            )

        return transition

    def animate_to_values(self, new_values: List[int]) -> None:
        old_nodes = [dict(n) for n in self.current_nodes]
        transition_nodes = self.build_transition_nodes(old_nodes, new_values)
        self.animating = True
        self.selected_index = None

        steps = 16

        def step(frame: int) -> None:
            t = ease_in_out(frame / steps)
            self.current_nodes = []
            for node in transition_nodes:
                self.current_nodes.append(
                    {
                        "value": node["value"],
                        "x": lerp(node["x"], node["tx"], t),
                        "y": lerp(node["y"], node["ty"], t),
                        "tx": node["tx"],
                        "ty": node["ty"],
                    }
                )
            self.draw_game_graph()

            if frame < steps:
                self.after(22, lambda: step(frame + 1))
            else:
                self.animating = False
                self.current_nodes = self.build_nodes_from_values(new_values)
                self.draw_game_graph()
                self.update_action_buttons()

                if (
                    self.state
                    and (not self.state.is_terminal())
                    and self.state.current_player == "computer"
                ):
                    self.after(450, self.computer_turn)

        step(0)

    def draw_game_graph(self) -> None:
        c = self.game_canvas
        c.delete("all")

        w = c.winfo_width()
        h = c.winfo_height()

        for i in range(6):
            y0 = 60 + i * (h - 120) / 5
            pts = []
            for x in range(0, w + 20, 25):
                y = y0 + 8 * math.sin(x / 80 + self.move_phase + i * 0.7)
                pts.extend([x, y])
            c.create_line(*pts, fill="#102242", width=1, smooth=True)

        for i in range(len(self.current_nodes) - 1):
            a = self.current_nodes[i]
            b = self.current_nodes[i + 1]
            c.create_line(
                a["x"], a["y"], b["x"], b["y"], fill=EDGE, width=2, smooth=True
            )

        for i, node in enumerate(self.current_nodes):
            x, y, value = node["x"], node["y"], node["value"]
            pulse = 1.0 + 0.06 * math.sin(self.move_phase * 3 + i * 0.8)
            r = 27 * pulse

            fill = {1: "#38bdf8", 2: "#60a5fa", 3: "#818cf8", 4: "#a78bfa"}[value]
            outline = ACCENT_2 if i == self.selected_index else ACCENT
            width_outline = 4 if i == self.selected_index else 2

            c.create_oval(
                x - r - 12,
                y - r - 12,
                x + r + 12,
                y + r + 12,
                fill="",
                outline=GLOW,
                width=2,
            )
            c.create_oval(
                x - r,
                y - r,
                x + r,
                y + r,
                fill=fill,
                outline=outline,
                width=width_outline,
            )
            c.create_text(
                x, y, text=str(value), fill=TEXT, font=("Segoe UI", 18, "bold")
            )

        if self.state is not None and not self.state.is_terminal():
            turn_color = GOOD if self.state.current_player == "human" else BAD
            c.create_text(
                w - 170,
                36,
                text=f"TURN: {self.state.current_player.upper()}",
                fill=turn_color,
                font=("Segoe UI", 16, "bold"),
            )

    def update_action_buttons(self) -> None:
        def set_enabled(btn: tk.Button, enabled: bool):
            btn.config(
                state=("normal" if enabled else "disabled"),
                bg=(PANEL_2 if enabled else "#1b2238"),
                fg=(TEXT if enabled else "#667085"),
                activebackground=(ACCENT_3 if enabled else "#1b2238"),
            )

        if (
            self.state is None
            or self.state.is_terminal()
            or self.animating
            or self.ai_busy
        ):
            set_enabled(self.take_btn, False)
            set_enabled(self.split2_btn, False)
            set_enabled(self.split4_btn, False)
            return

        if self.state.current_player != "human":
            set_enabled(self.take_btn, False)
            set_enabled(self.split2_btn, False)
            set_enabled(self.split4_btn, False)
            return

        if self.selected_index is None or self.selected_index >= len(
            self.current_nodes
        ):
            set_enabled(self.take_btn, False)
            set_enabled(self.split2_btn, False)
            set_enabled(self.split4_btn, False)
            return

        value = self.current_nodes[self.selected_index]["value"]
        set_enabled(self.take_btn, True)
        set_enabled(self.split2_btn, value == 2)
        set_enabled(self.split4_btn, value == 4)

    def on_canvas_click(self, event) -> None:
        if (
            self.state is None
            or self.state.current_player != "human"
            or self.animating
            or self.ai_busy
        ):
            return

        best_idx = None
        best_d2 = float("inf")
        for i, node in enumerate(self.current_nodes):
            dx = event.x - node["x"]
            dy = event.y - node["y"]
            d2 = dx * dx + dy * dy
            if d2 < best_d2 and d2 <= 45 * 45:
                best_d2 = d2
                best_idx = i

        self.selected_index = best_idx
        self.draw_game_graph()
        self.update_action_buttons()

        if best_idx is not None:
            value = self.current_nodes[best_idx]["value"]
            self.status_var.set(
                f"Selected number {value}. Choose one of the 3 action buttons."
            )

    def human_take(self) -> None:
        self.perform_human_action("take")

    def human_split2(self) -> None:
        self.perform_human_action("split2")

    def human_split4(self) -> None:
        self.perform_human_action("split4")

    def perform_human_action(self, action: str) -> None:
        if self.state is None or self.selected_index is None:
            return
        if self.animating or self.ai_busy or self.state.current_player != "human":
            return

        value = self.current_nodes[self.selected_index]["value"]

        if action == "take":
            move = Move("take", value)
        elif action == "split2" and value == 2:
            move = Move("split2")
        elif action == "split4" and value == 4:
            move = Move("split4")
        else:
            return

        self.history.insert("end", f"Human: {move.label()}\n")
        self.history.see("end")

        self.state = apply_move(self.state, move)
        self.refresh_game_view()

    def computer_turn(self) -> None:
        if (
            self.state is None
            or self.state.current_player != "computer"
            or self.state.is_terminal()
        ):
            return
        if self.animating:
            return

        self.ai_busy = True
        self.update_action_buttons()
        self.status_var.set("Computer is searching...")

        self.after(60, self._computer_turn_compute)

    def _computer_turn_compute(self) -> None:
        if self.state is None:
            return

        move, value, stats, elapsed = choose_computer_move(
            self.state,
            algorithm=self.algorithm_var.get(),
            depth=int(self.depth_var.get()),
        )

        self.total_nodes_generated += stats.nodes_generated
        self.total_nodes_evaluated += stats.nodes_evaluated
        self.computer_move_times.append(elapsed * 1000.0)

        self.history.insert(
            "end",
            f"Computer: {move.label()} | h={value:.2f} | "
            f"gen={stats.nodes_generated}, eval={stats.nodes_evaluated}, "
            f"time={elapsed * 1000.0:.2f} ms\n",
        )
        self.history.see("end")

        selected_value = (
            2 if move.kind == "split2" else 4 if move.kind == "split4" else move.value
        )
        self.selected_index = None
        if selected_value is not None:
            for i, node in enumerate(self.current_nodes):
                if node["value"] == selected_value:
                    self.selected_index = i
                    break

        self.draw_game_graph()
        self.status_var.set(f"Computer chose: {move.label()}")

        def finish_move():
            if self.state is None:
                return
            self.state = apply_move(self.state, move)
            self.ai_busy = False
            self.refresh_game_view()

        self.after(500, finish_move)

    def _animation_loop(self) -> None:
        self.move_phase += 0.04

        if self.current_screen == "menu":
            self.draw_menu_background()

        if self.current_screen == "game" and not self.animating:
            self.draw_game_graph()

        self.after(30, self._animation_loop)

    def draw_menu_background(self) -> None:
        c = self.menu_canvas
        c.delete("bg")
        w = c.winfo_width()
        h = c.winfo_height()

        for p in self.menu_particles:
            p["x"] += p["vx"]
            p["y"] += p["vy"]

            if p["x"] < 20 or p["x"] > w - 20:
                p["vx"] *= -1
            if p["y"] < 20 or p["y"] > h - 20:
                p["vy"] *= -1

        for i in range(len(self.menu_particles)):
            for j in range(i + 1, len(self.menu_particles)):
                a = self.menu_particles[i]
                b = self.menu_particles[j]
                dx = a["x"] - b["x"]
                dy = a["y"] - b["y"]
                d2 = dx * dx + dy * dy
                if d2 < 180 * 180:
                    c.create_line(
                        a["x"],
                        a["y"],
                        b["x"],
                        b["y"],
                        fill="#16345a",
                        width=1,
                        tags="bg",
                    )

        for p in self.menu_particles:
            r = p["r"] * (1 + 0.12 * math.sin(self.move_phase * 2 + p["x"] * 0.01))
            c.create_oval(
                p["x"] - r - 6,
                p["y"] - r - 6,
                p["x"] + r + 6,
                p["y"] + r + 6,
                fill="",
                outline="#16345a",
                width=1,
                tags="bg",
            )
            c.create_oval(
                p["x"] - r,
                p["y"] - r,
                p["x"] + r,
                p["y"] + r,
                fill=ACCENT_3,
                outline=ACCENT,
                width=1,
                tags="bg",
            )

        for k in range(4):
            pts = []
            y0 = 180 + k * 120
            for x in range(0, w + 20, 20):
                y = y0 + 25 * math.sin(x / 120 + self.move_phase + k)
                pts.extend([x, y])
            c.create_line(*pts, fill="#102242", width=2, smooth=True, tags="bg")

        c.tag_lower("bg")


if __name__ == "__main__":
    app = NumberGameApp()
    app.mainloop()
