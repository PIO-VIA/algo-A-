"""
╔══════════════════════════════════════════════════╗
║   Simulateur A* — Visualiseur Interactif v2      ║
║   Graphe par défaut + éditeur de graphe perso    ║
╚══════════════════════════════════════════════════╝
Dépendances : pip install matplotlib networkx
Lancement   : python astar_simulator.py
"""

import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import networkx as nx
import heapq

# ─── Palette ──────────────────────────────────────────────────────────────────
BG      = "#0d1117"
PANEL   = "#161b22"
PANEL2  = "#1c2128"
BORDER  = "#30363d"
ACCENT  = "#58a6ff"
GREEN   = "#3fb950"
ORANGE  = "#d29922"
RED     = "#f85149"
PURPLE  = "#bc8cff"
MUTED   = "#8b949e"
WHITE   = "#e6edf3"
YELLOW  = "#e3b341"

NODE_DEFAULT = "#21262d"
NODE_OPEN    = "#1c3a5e"
NODE_CLOSED  = "#3d1f00"
NODE_PATH    = "#0d3321"
NODE_START   = "#1a3a1a"
NODE_END     = "#3a1a1a"
EDGE_DEFAULT = "#30363d"
EDGE_PATH_C  = "#3fb950"

# ─── Graphe par défaut (tiré de l'image fournie) ──────────────────────────────
DEFAULT_NODES = {
    "A": (0.0, 3.0),
    "B": (2.0, 5.0),
    "C": (4.0, 3.5),
    "D": (2.0, 2.0),
    "E": (3.5, 0.5),
    "F": (5.5, 1.5),
    "G": (6.5, 4.5),
    "H": (8.5, 3.5),
}
DEFAULT_EDGES = [
    ("A","B", 3), ("A","D",10),
    ("B","C", 8), ("B","D", 2), ("B","G",12),
    ("C","D", 4), ("C","F", 3), ("C","G", 1),
    ("D","E", 5), ("E","F", 4),
    ("F","H", 7), ("G","H", 5),
]
DEFAULT_HEURISTICS = {
    "A":14,"B":12,"C":8,"D":10,"E":6,"F":4,"G":2,"H":0,
}
DEFAULT_START = "A"
DEFAULT_END   = "H"

# ─── A* pas-à-pas ─────────────────────────────────────────────────────────────
def astar_steps(nodes, edges, heuristics, start, end):
    adj = {n: [] for n in nodes}
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))

    open_heap = []
    came_from = {}
    g_score   = {n: float('inf') for n in nodes}
    f_score   = {n: float('inf') for n in nodes}
    g_score[start] = 0
    f_score[start] = heuristics.get(start, 0)
    heapq.heappush(open_heap, (f_score[start], 0, start))
    open_set   = {start}
    closed_set = set()
    steps      = []

    while open_heap:
        _, g_cur, current = heapq.heappop(open_heap)
        if current not in open_set:
            continue
        open_set.discard(current)

        h_cur = heuristics.get(current, 0)
        expl  = (
            f"🔍  Nœud choisi : {current}\n"
            f"     g({current}) = {g_score[current]:.1f}   "
            f"h({current}) = {h_cur:.1f}   "
            f"f = {f_score[current]:.1f}\n"
            f"     Meilleur f dans OPEN → on développe {current}."
        )

        if current == end:
            path = []
            node = end
            while node in came_from:
                path.append(node); node = came_from[node]
            path.append(start); path.reverse()
            steps.append({
                "open": sorted(open_set), "closed": sorted(closed_set | {current}),
                "current": current, "path": path, "done": True,
                "explanation": (
                    f"🏁  Destination {end} atteinte !\n"
                    f"     Chemin : {' → '.join(path)}\n"
                    f"     Coût total : {g_score[end]:.1f}"
                ),
                "g": dict(g_score), "f": dict(f_score),
            })
            return steps

        closed_set.add(current)
        updated = []
        for neighbor, w in adj[current]:
            if neighbor in closed_set:
                continue
            tentative_g = g_score[current] + w
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor]   = tentative_g
                f_score[neighbor]   = tentative_g + heuristics.get(neighbor, 0)
                heapq.heappush(open_heap, (f_score[neighbor], tentative_g, neighbor))
                open_set.add(neighbor)
                updated.append(f"{neighbor}(f={f_score[neighbor]:.1f})")

        if updated:
            expl += f"\n     Voisins mis à jour : {', '.join(updated)}"

        steps.append({
            "open": sorted(open_set), "closed": sorted(closed_set),
            "current": current, "path": [], "done": False,
            "explanation": expl,
            "g": dict(g_score), "f": dict(f_score),
        })

    steps.append({
        "open": [], "closed": sorted(closed_set), "current": None,
        "path": [], "done": True,
        "explanation": f"❌  Aucun chemin trouvé entre {start} et {end}.",
        "g": dict(g_score), "f": dict(f_score),
    })
    return steps

# ─── Fenêtre éditeur ──────────────────────────────────────────────────────────
class GraphEditor(tk.Toplevel):
    def __init__(self, master, nodes, edges, heuristics, start, end, callback):
        super().__init__(master)
        self.title("Éditeur de Graphe")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(800, 640)
        self.callback   = callback
        self.nodes      = dict(nodes)
        self.edges      = list(edges)
        self.heuristics = dict(heuristics)
        self.start_node = start
        self.end_node   = end
        self._build()
        self._refresh()
        self.grab_set()

    # ── Helpers UI ────────────────────────────────────────────────────────────
    def _frame(self, parent, title, color):
        f = tk.Frame(parent, bg=PANEL,
                     highlightbackground=BORDER, highlightthickness=1)
        f.pack(fill="x", padx=12, pady=6)
        tk.Label(f, text=title, bg=PANEL, fg=color,
                 font=("Courier New", 9, "bold"),
                 anchor="w", padx=12, pady=5).pack(fill="x")
        tk.Frame(f, bg=BORDER, height=1).pack(fill="x")
        return f

    def _btn(self, parent, text, cmd, bg=ACCENT, fg=BG):
        tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg,
                  activebackground=BORDER, activeforeground=WHITE,
                  relief="flat", bd=0, font=("Courier New",8,"bold"),
                  cursor="hand2", padx=8, pady=5).pack(side="left", padx=3, pady=4)

    def _entry(self, parent, lbl, var, width=6):
        tk.Label(parent, text=lbl, bg=PANEL, fg=MUTED,
                 font=("Courier New",8)).pack(side="left", padx=(4,1))
        tk.Entry(parent, textvariable=var, bg=PANEL2, fg=WHITE,
                 insertbackground=WHITE, relief="flat",
                 font=("Courier New",8), width=width,
                 highlightbackground=BORDER, highlightthickness=1
                 ).pack(side="left", padx=(0,3))

    def _listbox(self, parent, height=6):
        lb = tk.Listbox(parent, bg=PANEL2, fg=WHITE,
                        selectbackground=BORDER, relief="flat",
                        font=("Courier New",8), height=height,
                        highlightbackground=BORDER, highlightthickness=1)
        lb.pack(fill="x", padx=10, pady=4)
        return lb

    # ── Construction UI ───────────────────────────────────────────────────────
    def _build(self):
        tk.Label(self, text="⚙  Éditeur de Graphe", bg=BG, fg=WHITE,
                 font=("Courier New",13,"bold"), pady=8,
                 anchor="w", padx=16).pack(fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")

        # Scroll
        canvas = tk.Canvas(self, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.sf = tk.Frame(canvas, bg=BG)
        self.sf.bind("<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0,0), window=self.sf, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.bind_all("<MouseWheel>",
            lambda e: canvas.yview_scroll(int(-1*(e.delta/120)),"units"))

        # ① Nœuds
        s1 = self._frame(self.sf, "①  NŒUDS   (Nom, x, y)", ACCENT)
        self.lb_nodes = self._listbox(s1)
        row = tk.Frame(s1, bg=PANEL); row.pack(fill="x", padx=10, pady=2)
        self.vnn=tk.StringVar(); self.vnx=tk.StringVar(value="0"); self.vny=tk.StringVar(value="0")
        self._entry(row,"Nom:", self.vnn, 4)
        self._entry(row,"x:",   self.vnx, 5)
        self._entry(row,"y:",   self.vny, 5)
        br = tk.Frame(s1, bg=PANEL); br.pack(fill="x", padx=10, pady=(0,6))
        self._btn(br, "+ Ajouter nœud",     self._add_node)
        self._btn(br, "✕ Supprimer",        self._del_node, RED, WHITE)

        # ② Arêtes
        s2 = self._frame(self.sf, "②  ARÊTES   (De, Vers, Poids)", GREEN)
        self.lb_edges = self._listbox(s2)
        row2 = tk.Frame(s2, bg=PANEL); row2.pack(fill="x", padx=10, pady=2)
        self.veu=tk.StringVar(); self.vev=tk.StringVar(); self.vew=tk.StringVar(value="1")
        self._entry(row2,"De:",    self.veu, 4)
        self._entry(row2,"Vers:",  self.vev, 4)
        self._entry(row2,"Poids:", self.vew, 5)
        br2 = tk.Frame(s2, bg=PANEL); br2.pack(fill="x", padx=10, pady=(0,6))
        self._btn(br2, "+ Ajouter arête",  self._add_edge)
        self._btn(br2, "✕ Supprimer",      self._del_edge, RED, WHITE)

        # ③ Heuristiques
        s3 = self._frame(self.sf, "③  HEURISTIQUES   h(n) → destination", PURPLE)
        self.lb_h = self._listbox(s3)
        row3 = tk.Frame(s3, bg=PANEL); row3.pack(fill="x", padx=10, pady=2)
        self.vhn=tk.StringVar(); self.vhv=tk.StringVar(value="0")
        self._entry(row3,"Nœud:", self.vhn, 4)
        self._entry(row3,"h(n):", self.vhv, 6)
        br3 = tk.Frame(s3, bg=PANEL); br3.pack(fill="x", padx=10, pady=(0,6))
        self._btn(br3, "✎ Définir h(n)", self._set_h, PURPLE, BG)

        # ④ Départ / Arrivée
        s4 = self._frame(self.sf, "④  DÉPART  &  ARRIVÉE", YELLOW)
        row4 = tk.Frame(s4, bg=PANEL); row4.pack(fill="x", padx=10, pady=6)
        self.v_start=tk.StringVar(value=self.start_node)
        self.v_end  =tk.StringVar(value=self.end_node)
        for lbl, var in [("Départ:", self.v_start),("Arrivée:", self.v_end)]:
            tk.Label(row4, text=lbl, bg=PANEL, fg=MUTED,
                     font=("Courier New",8)).pack(side="left", padx=(0,2))
            tk.Entry(row4, textvariable=var, bg=PANEL2, fg=WHITE,
                     insertbackground=WHITE, relief="flat",
                     font=("Courier New",9,"bold"), width=4,
                     highlightbackground=BORDER, highlightthickness=1
                     ).pack(side="left", padx=(0,14))

        # Bas
        tk.Frame(self.sf, bg=BORDER, height=1).pack(fill="x", pady=8)
        bot = tk.Frame(self.sf, bg=BG, pady=6)
        bot.pack(fill="x", padx=12)
        tk.Button(bot, text="⟳ Réinitialiser (défaut)", command=self._reset,
                  bg=PANEL, fg=ORANGE, activebackground=BORDER,
                  activeforeground=ORANGE, relief="flat", bd=0,
                  font=("Courier New",8), cursor="hand2", padx=10, pady=7,
                  highlightbackground=BORDER, highlightthickness=1
                  ).pack(side="left", padx=3)
        tk.Button(bot, text="✕ Annuler", command=self.destroy,
                  bg=PANEL, fg=MUTED, activebackground=BORDER,
                  activeforeground=WHITE, relief="flat", bd=0,
                  font=("Courier New",8), cursor="hand2", padx=10, pady=7,
                  highlightbackground=BORDER, highlightthickness=1
                  ).pack(side="right", padx=3)
        tk.Button(bot, text="✓ Appliquer & Lancer", command=self._apply,
                  bg=GREEN, fg=BG, activebackground="#5af57e",
                  activeforeground=BG, relief="flat", bd=0,
                  font=("Courier New",9,"bold"), cursor="hand2",
                  padx=14, pady=7).pack(side="right", padx=6)

    def _refresh(self):
        self.lb_nodes.delete(0,"end")
        for n,(x,y) in sorted(self.nodes.items()):
            self.lb_nodes.insert("end", f"  {n}   x={x}   y={y}")
        self.lb_edges.delete(0,"end")
        for u,v,w in self.edges:
            self.lb_edges.insert("end", f"  {u} ─── {v}   poids = {w}")
        self.lb_h.delete(0,"end")
        for n in sorted(self.nodes.keys()):
            self.lb_h.insert("end", f"  h({n}) = {self.heuristics.get(n,'?')}")

    def _add_node(self):
        name = self.vnn.get().strip().upper()
        try: x,y = float(self.vnx.get()), float(self.vny.get())
        except ValueError:
            messagebox.showerror("Erreur","x et y doivent être des nombres.",parent=self); return
        if not name:
            messagebox.showerror("Erreur","Nom vide.",parent=self); return
        self.nodes[name] = (x,y)
        if name not in self.heuristics: self.heuristics[name] = 0
        self._refresh()

    def _del_node(self):
        sel = self.lb_nodes.curselection()
        if not sel: return
        name = sorted(self.nodes.keys())[sel[0]]
        del self.nodes[name]
        self.heuristics.pop(name,None)
        self.edges = [(u,v,w) for u,v,w in self.edges if u!=name and v!=name]
        self._refresh()

    def _add_edge(self):
        u=self.veu.get().strip().upper(); v=self.vev.get().strip().upper()
        try: w=float(self.vew.get())
        except ValueError:
            messagebox.showerror("Erreur","Poids doit être un nombre.",parent=self); return
        if u not in self.nodes or v not in self.nodes:
            messagebox.showerror("Erreur",f"Nœud(s) inconnu(s).",parent=self); return
        self.edges = [(a,b,c) for a,b,c in self.edges
                      if not ((a==u and b==v) or (a==v and b==u))]
        self.edges.append((u,v,int(w) if w==int(w) else w))
        self._refresh()

    def _del_edge(self):
        sel = self.lb_edges.curselection()
        if not sel: return
        del self.edges[sel[0]]
        self._refresh()

    def _set_h(self):
        name=self.vhn.get().strip().upper()
        try: val=float(self.vhv.get())
        except ValueError:
            messagebox.showerror("Erreur","h(n) doit être un nombre.",parent=self); return
        if name not in self.nodes:
            messagebox.showerror("Erreur",f"Nœud inconnu : {name}",parent=self); return
        self.heuristics[name] = int(val) if val==int(val) else val
        self._refresh()

    def _reset(self):
        self.nodes=dict(DEFAULT_NODES); self.edges=list(DEFAULT_EDGES)
        self.heuristics=dict(DEFAULT_HEURISTICS)
        self.v_start.set(DEFAULT_START); self.v_end.set(DEFAULT_END)
        self._refresh()

    def _apply(self):
        s=self.v_start.get().strip().upper(); e=self.v_end.get().strip().upper()
        if s not in self.nodes:
            messagebox.showerror("Erreur",f"Départ inconnu : {s}",parent=self); return
        if e not in self.nodes:
            messagebox.showerror("Erreur",f"Arrivée inconnue : {e}",parent=self); return
        self.callback(self.nodes, self.edges, self.heuristics, s, e)
        self.destroy()

# ─── Application principale ───────────────────────────────────────────────────
class AStarApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Simulateur A*")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(1160, 740)

        self.nodes      = dict(DEFAULT_NODES)
        self.edges      = list(DEFAULT_EDGES)
        self.heuristics = dict(DEFAULT_HEURISTICS)
        self.start_node = DEFAULT_START
        self.end_node   = DEFAULT_END
        self.steps      = []
        self.step_idx   = 0

        self._build_ui()
        self._recompute()

    # ── Construction UI ───────────────────────────────────────────────────────
    def _build_ui(self):
        # En-tête
        header = tk.Frame(self, bg=BG, pady=10)
        header.pack(fill="x", padx=20)
        tk.Label(header, text="Simulateur", bg=BG, fg=MUTED,
                 font=("Courier New",11)).pack(side="left")
        tk.Label(header, text="  A*  ", bg=BG, fg=ACCENT,
                 font=("Courier New",22,"bold")).pack(side="left")
        self.route_lbl = tk.Label(header, text="", bg=BG, fg=WHITE,
                                   font=("Courier New",14))
        self.route_lbl.pack(side="left")
        tk.Button(header, text="⚙  Éditer le graphe",
                  command=self._open_editor,
                  bg=PANEL, fg=ACCENT, activebackground=BORDER,
                  activeforeground=ACCENT, relief="flat", bd=0,
                  font=("Courier New",9,"bold"), cursor="hand2",
                  padx=12, pady=6,
                  highlightbackground=BORDER, highlightthickness=1
                  ).pack(side="right")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")

        # Corps
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=10)

        # Gauche : graphe
        left = tk.Frame(body, bg=PANEL,
                        highlightbackground=BORDER, highlightthickness=1)
        left.pack(side="left", fill="both", expand=True)
        self.fig, self.ax = plt.subplots(figsize=(7,5))
        self.fig.patch.set_facecolor(PANEL)
        self.ax.set_facecolor(PANEL)
        self.canvas_mpl = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas_mpl.get_tk_widget().pack(fill="both", expand=True)

        # Droite
        right = tk.Frame(body, bg=BG, width=365)
        right.pack(side="right", fill="y", padx=(12,0))
        right.pack_propagate(False)

        # Heuristiques
        hf = tk.Frame(right, bg=PANEL,
                      highlightbackground=BORDER, highlightthickness=1)
        hf.pack(fill="x", pady=(0,8))
        tk.Label(hf, text="HEURISTIQUES  h(n)", bg=PANEL, fg=PURPLE,
                 font=("Courier New",9,"bold"), anchor="w",
                 padx=12, pady=5).pack(fill="x")
        tk.Frame(hf, bg=BORDER, height=1).pack(fill="x")
        self.h_display = tk.Label(hf, text="", bg=PANEL, fg=WHITE,
                                   font=("Courier New",8), anchor="w",
                                   justify="left", padx=12, pady=5,
                                   wraplength=340)
        self.h_display.pack(fill="x")

        # Explication
        ef = tk.Frame(right, bg=PANEL,
                      highlightbackground=BORDER, highlightthickness=1)
        ef.pack(fill="x", pady=(0,8))
        tk.Label(ef, text="EXPLICATION", bg=PANEL, fg=ACCENT,
                 font=("Courier New",9,"bold"), anchor="w",
                 padx=12, pady=5).pack(fill="x")
        tk.Frame(ef, bg=BORDER, height=1).pack(fill="x")
        self.expl_var = tk.StringVar()
        tk.Label(ef, textvariable=self.expl_var, bg=PANEL, fg=WHITE,
                 font=("Courier New",8), anchor="nw", justify="left",
                 wraplength=340, padx=12, pady=8).pack(fill="x")

        # Tables OPEN / CLOSED
        tables = tk.Frame(right, bg=BG)
        tables.pack(fill="both", expand=True, pady=(0,8))
        self.open_tv   = self._make_table(tables,"OPEN",  ACCENT,"left")
        self.closed_tv = self._make_table(tables,"CLOSED",ORANGE,"right")

        # Légende
        legend = tk.Frame(right, bg=PANEL,
                          highlightbackground=BORDER, highlightthickness=1)
        legend.pack(fill="x", pady=(0,8))
        items = [
            ("⬤",GREEN,"Départ"),("⬤",RED,"Arrivée"),
            ("⬤",ACCENT,"OPEN"),("⬤",ORANGE,"CLOSED"),
            ("⬤",PURPLE,"Courant"),("⬤",GREEN,"Chemin"),
        ]
        for i,(sym,col,lbl) in enumerate(items):
            cell = tk.Frame(legend, bg=PANEL)
            cell.grid(row=i//3, column=i%3, padx=8, pady=3, sticky="w")
            tk.Label(cell,text=sym,fg=col,bg=PANEL,
                     font=("Courier New",10)).pack(side="left")
            tk.Label(cell,text=" "+lbl,fg=MUTED,bg=PANEL,
                     font=("Courier New",7)).pack(side="left")

        # Contrôles
        ctrl = tk.Frame(right, bg=BG)
        ctrl.pack(fill="x")
        bc = dict(bg=PANEL,fg=WHITE,activebackground=BORDER,
                  activeforeground=WHITE,relief="flat",bd=0,
                  font=("Courier New",10,"bold"),cursor="hand2",
                  padx=14,pady=8,
                  highlightbackground=BORDER,highlightthickness=1)
        self.btn_prev = tk.Button(ctrl, text="◀  Préc", **bc,
                                   command=self._prev)
        self.btn_prev.pack(side="left", fill="x", expand=True, padx=(0,5))
        self.btn_next = tk.Button(ctrl, text="Suiv  ▶",
                                   **{**bc, "bg": ACCENT, "fg": BG,
                                      "activebackground": "#79b8ff",
                                      "activeforeground": BG},
                                   command=self._next)
        self.btn_next.pack(side="left", fill="x", expand=True)

        self.step_label = tk.Label(right, text="", bg=BG, fg=MUTED,
                                    font=("Courier New",8))
        self.step_label.pack(pady=(5,0))

    def _make_table(self, parent, title, color, side):
        frame = tk.Frame(parent, bg=PANEL,
                         highlightbackground=BORDER, highlightthickness=1)
        frame.pack(side=side, fill="both", expand=True,
                   padx=(0,5) if side=="left" else 0)
        tk.Label(frame, text=title, bg=PANEL, fg=color,
                 font=("Courier New",9,"bold"), anchor="w",
                 padx=10, pady=5).pack(fill="x")
        tk.Frame(frame, bg=BORDER, height=1).pack(fill="x")
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Treeview", background=PANEL, foreground=WHITE,
                         fieldbackground=PANEL, rowheight=20,
                         font=("Courier New",8))
        style.configure("Treeview.Heading", background=BG, foreground=MUTED,
                         font=("Courier New",7,"bold"), relief="flat")
        style.map("Treeview", background=[("selected",BORDER)])
        cols = ("N","g","h","f")
        tv = ttk.Treeview(frame, columns=cols, show="headings", height=7)
        for c,w in [("N",30),("g",45),("h",45),("f",45)]:
            tv.heading(c,text=c); tv.column(c,width=w,anchor="center")
        tv.pack(fill="both", expand=True, padx=2, pady=2)
        return tv

    # ── Logique ───────────────────────────────────────────────────────────────
    def _recompute(self):
        G = nx.Graph()
        for n in self.nodes: G.add_node(n)
        for u,v,w in self.edges: G.add_edge(u,v,weight=w)
        self.G = G
        self.steps    = astar_steps(self.nodes,self.edges,self.heuristics,
                                    self.start_node,self.end_node)
        self.step_idx = 0
        self.route_lbl.config(text=f"  {self.start_node} → {self.end_node}")
        parts = [f"h({n})={v}" for n,v in sorted(self.heuristics.items())]
        self.h_display.config(text="  ".join(parts))
        self._render(0)

    def _open_editor(self):
        GraphEditor(self, self.nodes, self.edges, self.heuristics,
                    self.start_node, self.end_node, self._on_update)

    def _on_update(self, nodes, edges, heuristics, start, end):
        self.nodes=nodes; self.edges=edges; self.heuristics=heuristics
        self.start_node=start; self.end_node=end
        self._recompute()

    def _prev(self):
        if self.step_idx > 0:
            self.step_idx -= 1; self._render(self.step_idx)

    def _next(self):
        if self.step_idx < len(self.steps)-1:
            self.step_idx += 1; self._render(self.step_idx)

    # ── Rendu ─────────────────────────────────────────────────────────────────
    def _render(self, idx):
        if not self.steps: return
        s     = self.steps[idx]
        total = len(self.steps)

        self.step_label.config(text=f"Étape {idx+1} / {total}")
        self.btn_prev.config(state="normal" if idx>0 else "disabled")
        self.btn_next.config(
            state="normal" if idx<total-1 else "disabled",
            text="Terminé ✓" if s["done"] else "Suiv  ▶",
            bg=GREEN if s["done"] else ACCENT,
        )

        # Graphe
        self.ax.clear()
        self.ax.set_facecolor(PANEL); self.ax.axis("off")

        open_set   = set(s["open"])
        closed_set = set(s["closed"])
        current    = s["current"]
        path_nodes = set(s["path"])
        path_edges = set(zip(s["path"],s["path"][1:])) if s["path"] else set()

        node_colors, border_colors = [], []
        for n in self.G.nodes():
            if n == self.start_node:
                node_colors.append(NODE_START); border_colors.append(GREEN)
            elif n == self.end_node:
                node_colors.append(NODE_END); border_colors.append(RED)
            elif s["done"] and n in path_nodes:
                node_colors.append(NODE_PATH); border_colors.append(GREEN)
            elif n == current:
                node_colors.append("#2d1f47"); border_colors.append(PURPLE)
            elif n in closed_set:
                node_colors.append(NODE_CLOSED); border_colors.append(ORANGE)
            elif n in open_set:
                node_colors.append(NODE_OPEN); border_colors.append(ACCENT)
            else:
                node_colors.append(NODE_DEFAULT); border_colors.append(BORDER)

        edge_colors, edge_widths = [], []
        for u,v in self.G.edges():
            if s["done"] and ((u,v) in path_edges or (v,u) in path_edges):
                edge_colors.append(EDGE_PATH_C); edge_widths.append(3.5)
            else:
                edge_colors.append(EDGE_DEFAULT); edge_widths.append(1.2)

        nx.draw_networkx_edges(self.G, self.nodes, ax=self.ax,
                               edge_color=edge_colors, width=edge_widths, alpha=0.85)
        nx.draw_networkx_nodes(self.G, self.nodes, ax=self.ax,
                               node_color=node_colors, edgecolors=border_colors,
                               node_size=680, linewidths=2.5)
        nx.draw_networkx_labels(self.G, self.nodes, ax=self.ax,
                                font_color=WHITE, font_size=10,
                                font_family="Courier New", font_weight="bold")

        # Poids arêtes
        ew = {(u,v):w for u,v,w in self.edges}
        nx.draw_networkx_edge_labels(self.G, self.nodes, edge_labels=ew,
                                     ax=self.ax, font_color=MUTED,
                                     font_size=8, font_family="Courier New",
                                     bbox=dict(boxstyle="round,pad=0.2",
                                               fc=PANEL, ec="none", alpha=0.85))

        # Score f sous chaque nœud
        f_scores = s["f"]
        for n,(x,y) in self.nodes.items():
            if f_scores.get(n, float('inf')) < float('inf'):
                self.ax.text(x, y-0.3, f"f={f_scores[n]:.1f}",
                             color=ACCENT, fontsize=6.5, ha="center", va="top",
                             fontfamily="Courier New",
                             bbox=dict(boxstyle="round,pad=0.15",
                                       fc=BG, ec="none", alpha=0.75))

        self.canvas_mpl.draw()

        # Tables
        for tv in (self.open_tv, self.closed_tv):
            for row in tv.get_children(): tv.delete(row)

        for n in sorted(open_set):
            g=s["g"].get(n,float('inf')); h=self.heuristics.get(n,0); f=s["f"].get(n,float('inf'))
            tag = "cur" if n==current else ""
            self.open_tv.insert("","end", values=(
                n,
                f"{g:.1f}" if g<1e9 else "∞",
                h,
                f"{f:.1f}" if f<1e9 else "∞"
            ), tags=(tag,))
        self.open_tv.tag_configure("cur", foreground=PURPLE)

        for n in sorted(closed_set):
            g=s["g"].get(n,float('inf')); h=self.heuristics.get(n,0); f=s["f"].get(n,float('inf'))
            self.closed_tv.insert("","end", values=(
                n,
                f"{g:.1f}" if g<1e9 else "∞",
                h,
                f"{f:.1f}" if f<1e9 else "∞"
            ))

        self.expl_var.set(s["explanation"])

# ─── Lancement ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = AStarApp()
    app.mainloop()