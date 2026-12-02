"""Builds the System Design diagrams of the final report as editable draw.io files.

One black-and-white visual language, the same as the Workshop 3 diagram:
stick figure = real customer, robot = learning agent, folded page = data,
circle = supervised model, hexagon = reward, dotted lines = annotations.

    python docs/final/figures/make_diagrams.py      # writes figures/*.drawio

Open a file in draw.io (app.diagrams.net or the desktop app) to edit it and
export it to PDF/PNG for the LaTeX document.
"""
from __future__ import annotations

from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "fontFamily=Helvetica;fontColor=#000000;"
LINE = "strokeColor=#000000;fillColor=#FFFFFF;"
ROBOT = "https://icons.diagrams.net/assets/material-symbols/1/Robot.svg"


class Diagram:
    def __init__(self, name: str, title: str) -> None:
        self.name, self.cells, self._n = name, [], 0
        self.text("title", 0, 0, 1240, 30, title, size=18, bold=True, align="center")

    def title_width(self, w: int) -> None:
        """Centre the title over a diagram narrower than the default 1240 px."""
        self.cells[0] = self.cells[0].replace('width="1240"', f'width="{w}"')

    # ── shapes ───────────────────────────────────────────────────────────────
    def _vertex(self, cid, x, y, w, h, label, style):
        self.cells.append(
            f'<mxCell id="{cid}" value="{escape(label)}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return cid

    def box(self, cid, x, y, w, h, label="", size=12, bold=False, align="center", valign="middle", dashed=False):
        st = (f"rounded=0;whiteSpace=wrap;html=1;{LINE}{FONT}fontSize={size};align={align};"
              f"verticalAlign={valign};spacingLeft=4;spacingRight=4;" + ("fontStyle=1;" if bold else "")
              + ("dashed=1;dashPattern=6 4;" if dashed else ""))
        return self._vertex(cid, x, y, w, h, label, st)

    def text(self, cid, x, y, w, h, label, size=12, bold=False, align="left"):
        st = f"text;html=1;whiteSpace=wrap;{FONT}fontSize={size};align={align};verticalAlign=middle;" + (
            "fontStyle=1;" if bold else "")
        return self._vertex(cid, x, y, w, h, label, st)

    def actor(self, cid, x, y, label):
        st = f"shape=umlActor;{self._outside(False)}html=1;outlineConnect=0;{LINE}{FONT}fontSize=12;"
        return self._vertex(cid, x, y, 30, 60, label, st)

    @staticmethod
    def _outside(top: bool) -> str:
        """Label outside the shape, unwrapped (line breaks come from <br>)."""
        return ("verticalLabelPosition=top;verticalAlign=bottom;" if top
                else "verticalLabelPosition=bottom;verticalAlign=top;") + "whiteSpace=nowrap;"

    def page(self, cid, x, y, label, w=50, h=65, top=False):
        st = f"shape=note;size=16;html=1;{self._outside(top)}{LINE}{FONT}fontSize=12;"
        return self._vertex(cid, x, y, w, h, label, st)

    def circle(self, cid, x, y, label, d=70, top=False):
        st = f"ellipse;html=1;aspect=fixed;{self._outside(top)}{LINE}{FONT}fontSize=12;"
        return self._vertex(cid, x, y, d, d, label, st)

    def hexagon(self, cid, x, y, w, h, label):
        st = f"shape=hexagon;perimeter=hexagonPerimeter2;size=0.2;whiteSpace=wrap;html=1;{LINE}{FONT}fontSize=12;"
        return self._vertex(cid, x, y, w, h, label, st)

    def rhombus(self, cid, x, y, w, h, label):
        return self._vertex(cid, x, y, w, h, label, f"rhombus;whiteSpace=wrap;html=1;{LINE}{FONT}fontSize=12;")

    def agent(self, cid, x, y, label, w=120, h=120):
        """Box with a robot icon and the agent's name under it (Workshop 3 style)."""
        self.box(cid, x, y, w, h, label, valign="bottom")
        self._vertex(cid + "_icon", x + (w - 52) / 2, y + 12, 52, 52, "",
                     f"shape=image;html=1;imageAspect=0;aspect=fixed;image={ROBOT};")
        return cid

    def stack(self, prefix, x, y, w, rows, h=20, size=11, align="center"):
        """Column of joined rows, like the action list of the Workshop 3 diagram."""
        for i, r in enumerate(rows):
            self.box(f"{prefix}{i}", x, y + i * h, w, h, r, size=size, align=align)
        return [f"{prefix}{i}" for i in range(len(rows))]

    def table(self, prefix, x, y, widths, rows, h=22, size=11, aligns=None):
        """Grid of joined cells; the first row is the header (bold). ``rows`` holds
        lists of cell texts; a row may also be (texts, height) for taller rows."""
        aligns = aligns or ["center"] * len(widths)
        cy = y
        for r, row in enumerate(rows):
            texts, rh = (row if isinstance(row, tuple) else (row, h))
            cx = x
            for c, (txt, w) in enumerate(zip(texts, widths)):
                self.box(f"{prefix}_{r}_{c}", cx, cy, w, rh, txt, size=size, bold=(r == 0),
                         align="center" if r == 0 else aligns[c])
                cx += w
            cy += rh
        return f"{prefix}_0_0", cy

    # ── connectors ───────────────────────────────────────────────────────────
    def edge(self, src, dst, label="", ortho=False, dashed=False, arrow=True, size=11, extra="", points=()):
        self._n += 1
        st = ("html=1;strokeColor=#000000;labelBackgroundColor=#FFFFFF;" + FONT + f"fontSize={size};"
              + ("edgeStyle=orthogonalEdgeStyle;rounded=0;" if ortho else "")
              + ("dashed=1;dashPattern=6 4;" if dashed else "")
              + ("endArrow=classic;" if arrow else "endArrow=none;") + extra)
        self.cells.append(
            f'<mxCell id="e{self._n}" value="{escape(label)}" style="{st}" edge="1" parent="1" '
            f'source="{src}" target="{dst}"><mxGeometry relative="1" as="geometry">'
            + (f'<Array as="points">{"".join(f"<mxPoint x=\"{px}\" y=\"{py}\"/>" for px, py in points)}</Array>'
               if points else "") + '</mxGeometry></mxCell>')

    def note(self, src, dst):
        """Dotted annotation line (no arrow)."""
        self._n += 1
        st = "html=1;endArrow=none;strokeColor=#000000;dashed=1;dashPattern=1 3;strokeWidth=2;"
        self.cells.append(
            f'<mxCell id="e{self._n}" style="{st}" edge="1" parent="1" source="{src}" target="{dst}">'
            f'<mxGeometry relative="1" as="geometry"/></mxCell>')

    # ── output ───────────────────────────────────────────────────────────────
    def model(self) -> str:
        return ('<mxGraphModel adaptiveColors="none" background="#FFFFFF"><root><mxCell id="0"/>'
                '<mxCell id="1" parent="0"/>' + "".join(self.cells) + "</root></mxGraphModel>")

    def save(self) -> Path:
        path = OUT / f"{self.name}.drawio"
        path.write_text(f'<mxfile host="drawio"><diagram name="{self.name}" id="{self.name}">'
                        f"{self.model()}</diagram></mxfile>\n", encoding="utf-8")
        return path


# ═════════════════════════════════════════════════════════════════════════════
def system_overview() -> Diagram:
    """Fig. 1: one episode of the two-agent system."""
    d = Diagram("fig_system_overview", "Multi-agent retention system: one episode")
    # A. perception and offer
    d.box("boxA", 20, 130, 1220, 210)
    d.text("labA", 30, 135, 260, 24, "A. Perception and offer", size=13, bold=True)
    d.actor("cust", 70, 190, "Customer")
    d.page("rec", 190, 188, "Member, transactions<br>and daily logs")
    d.circle("judge1", 330, 185, "Judge<br>XGBoost (W1)")
    d.box("lstm", 480, 175, 130, 36, "Weekly LSTM (W2)")
    d.box("vae", 480, 235, 130, 36, "VAE encoder (W4)")
    d.page("state", 690, 188, "State s")
    d.agent("retA", 820, 165, "Retention agent<br>DQN / PPO", w=120, h=120)
    acts = d.stack("act", 995, 165, 215, ["0 Send content re-engagement", "1 Reactivate dormant listener",
                                          "2 Trend recovery push", "3 Completion booster",
                                          "4 Listening intensifier", "5 Do nothing"])
    d.edge("cust", "rec")
    d.edge("rec", "judge1")
    d.edge("judge1", "lstm", ortho=True)
    d.edge("judge1", "vae", ortho=True)
    d.edge("lstm", "state", ortho=True)
    d.edge("vae", "state", ortho=True)
    d.edge("state", "retA")
    d.note("retA", acts[2])
    for cid, x, w, label, target in (
            ("t1", 20, 150, "Real manual-renewal<br>customer at the cutoff", "cust"),
            ("t2", 305, 120, "48 features and<br>p<sub>churn</sub> before", "judge1"),
            ("t3", 470, 150, "Listening forecast and<br>8-value latent code z", "lstm"),
            ("t4", 635, 170, "Judge features (raw, norm<br>or none) + p<sub>churn</sub> + DL", "state"),
            ("t5", 825, 110, "Chooses one<br>valid action", "retA")):
        d.box(cid, x, 45, w, 50, label)
        d.note(cid, target)
    # B. response and rewards
    d.box("boxB", 20, 420, 1220, 250)
    d.text("labB", 30, 425, 260, 24, "B. Response and rewards", size=13, bold=True)
    d.agent("custB", 40, 475, "Customer agent<br>PPO (frozen)", w=120, h=120)
    d.rhombus("acc", 225, 495, 90, 80, "Accept?")
    d.page("logs", 395, 502, "Offer written<br>into the logs", top=True)
    d.circle("judge2", 535, 500, "Judge<br>XGBoost (W1)", top=True)
    d.hexagon("rew", 700, 498, 130, 75, "Rewards")
    d.agent("retB", 1000, 475, "Retention agent<br>DQN / PPO", w=120, h=120)
    d.edge("retA", "custB", "Proposes offer a", ortho=True, size=12,
           extra="exitX=0.5;exitY=1;entryX=0.5;entryY=0;", points=[(880, 380), (100, 380)])
    d.edge("custB", "acc")
    d.edge("acc", "logs", "yes")
    d.edge("logs", "judge2", "new features")
    d.edge("judge2", "rew", "p<sub>after</sub>")
    d.edge("acc", "rew", "no: p<sub>after</sub> = p<sub>before</sub>, no cost", ortho=True,
           extra="exitX=0.5;exitY=1;entryX=0.5;entryY=1;", points=[(270, 640), (765, 640)])
    d.edge("rew", "retB", "r<sub>ret</sub>", size=12)
    for cid, x, w, label, target in (
            ("b1", 25, 150, "Accepts or rejects from its<br>own utility; trained first,<br>then frozen", "custB"),
            ("b2", 345, 150, "1 to 8 extra listening days;<br>cost c<sub>a</sub> is paid only<br>if accepted", "logs"),
            ("b3", 510, 120, "Re-scores the<br>changed customer", "judge2"),
            ("b4", 650, 240, "r<sub>ret</sub> = (p<sub>before</sub> − p<sub>after</sub>)(1 − c<sub>a</sub>)<br>"
                             "u<sub>cust</sub> = utility of the accepted offer", "rew"),
            ("b5", 985, 150, "Learns from r<sub>ret</sub>;<br>one decision per episode", "retB")):
        d.box(cid, x, 710, w, 60, label)
        d.note(target, cid)
    return d


def retention_observation() -> Diagram:
    """Fig. 2a: what the retention agent sees, and the seven observation variants."""
    d = Diagram("fig_retention_observation", "Retention agent: observation")
    d.title_width(860)
    d.box("obs", 20, 50, 400, 330)
    d.text("obsT", 30, 54, 380, 26, "Observation s (one vector)", size=13, bold=True)
    d.box("o1", 40, 90, 360, 46, "Judge features<br>raw 48 | normalised 94 | none 0")
    d.box("o2", 40, 146, 360, 30, "p<sub>churn</sub> from the judge (1)")
    d.box("o3", 40, 186, 360, 76, "Trajectory, weekly LSTM of W2 (5)<br>expected active days, log seconds and log songs<br>"
                                   "for next week; change vs the last observed week")
    d.box("o4", 40, 272, 360, 46, "Latent code z, VAE of W4 (8)<br>compressed judge features")
    d.text("o5", 40, 328, 360, 40, "Dimension from 14 (deep blocks only)<br>to 108 (normalised + deep blocks)", size=11,
           align="center")
    d.text("varT", 460, 50, 400, 26, "Observation variants of the ablation", size=13, bold=True)
    first, _ = d.table("var", 460, 84, [150, 95, 105, 50], [
        ["Variant", "Judge block", "Deep blocks", "Size"],
        ["1 baseline", "raw", "none", "49"], ["2 baseline norm", "normalised", "none", "95"],
        ["3 baseline traj", "raw", "trajectory", "54"], ["4 baseline vae", "raw", "latent", "57"],
        ["5 baseline dl", "raw", "both", "62"], ["6 dl only", "none", "both", "14"],
        ["7 norm dl", "normalised", "both", "108"]], h=30, size=12, aligns=["left", "center", "center", "center"])
    d.edge("obs", first, "variants", ortho=True, extra="exitX=1;exitY=0.2;entryX=0;entryY=0.5;")
    return d


def retention_networks() -> Diagram:
    """Fig. 2b: the two networks of the retention agent and its actions."""
    d = Diagram("fig_retention_networks", "Retention agent: networks and actions")
    d.title_width(980)
    d.agent("robot", 100, 45, "Retention agent", w=140, h=100)
    d.text("in", 20, 190, 60, 30, "state s", size=12, align="center")
    d.table("dqn", 20, 180, [300], [["DQN: Q-network"], ["Linear n → 128, ReLU"], ["Linear 128 → 128, ReLU"],
                                    ["Linear 128 → 6: Q(s, a)"]], h=26, size=12)
    d.table("ppo", 20, 320, [300], [["PPO: actor-critic"], ["Linear n → 128, ReLU"], ["Linear 128 → 128, ReLU"]],
            h=26, size=12)
    d.box("ppoV", 20, 398, 150, 26, "value 128 → 1: V(s)", size=12)
    d.box("ppoP", 170, 398, 150, 26, "policy 128 → 6: π(a|s)", size=12)
    d.note("robot", "dqn_0_0")
    d.rhombus("mask", 370, 262, 130, 90, "Valid<br>actions only")
    d.table("acts", 540, 180, [200, 210, 50], [
        ["Action", "Valid when the customer", "Cost"],
        ["0 Send content re-engagement", "listened in the last 90 days", "0.05"],
        ["1 Reactivate dormant listener", "has not listened for over 7 days", "0.04"],
        ["2 Trend recovery push", "listens less in January<br>than in December", "0.06"],
        ["3 Completion booster", "listened in January, under<br>50 % of songs completed", "0.05"],
        ["4 Listening intensifier", "listened in January, under<br>2,000 s per listening day", "0.04"],
        ["5 Do nothing", "always", "0"]], h=36, size=12, aligns=["left", "left", "center"])
    d.edge("dqn_3_0", "mask", "argmax Q", ortho=True, extra="exitX=1;exitY=0.5;entryX=0.5;entryY=0;")
    d.edge("ppoP", "mask", "sample π", ortho=True, extra="exitX=1;exitY=0.5;entryX=0.5;entryY=1;")
    d.edge("mask", "acts_3_0", "a", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.box("n2", 20, 460, 300, 56, "DQN and PPO see the same state and are<br>trained separately, 3 configurations each")
    d.note("ppoV", "n2")
    d.box("n1", 540, 460, 460, 56, "An accepted offer writes 1 to 8 extra days of listening into<br>"
                                   "the logs; the cost is charged only when the customer accepts")
    d.note("acts_6_1", "n1")
    return d


def customer_agent() -> Diagram:
    """Fig. 3: the customer agent, its network and its utility."""
    d = Diagram("fig_customer_agent", "Customer agent: observation, network and utility")
    d.box("obs", 20, 60, 330, 300)
    d.text("obsT", 30, 64, 310, 26, "Observation (58 values)", size=13, bold=True)
    d.box("c1", 40, 100, 290, 60, "Customer features (48)<br>the judge's features of this customer")
    d.box("c2", 40, 175, 290, 40, "Offer received, one-hot (5)")
    d.box("c3", 40, 230, 290, 110, "Context (5)<br>offer is favourable for me (0/1)<br>days since last listening<br>"
                                   "listened in January (0/1)<br>listening is declining (0/1)<br>tenure")
    d.table("cb", 420, 106, [180], [["Customer branch"], ["48 → 64, ReLU"], ["64 → 32, ReLU"]], h=24)
    d.table("ob", 420, 240, [180], [["Offer branch"], ["10 → 16, ReLU"]], h=24)
    d.table("sh", 670, 170, [170], [["Shared layer"], ["48 → 32, ReLU"]], h=24)
    d.table("hd", 900, 170, [110, 110], [["Policy 32 → 2", "Value 32 → 1"], ["reject | accept", "V(s)"]], h=24)
    d.agent("robot", 1160, 140, "Customer agent<br>PPO", w=120, h=110)
    d.edge("c1", "cb_0_0", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge("c2", "ob_0_0", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge("c3", "ob_1_0", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge("cb_2_0", "sh_0_0", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge("ob_1_0", "sh_1_0", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge("sh_1_0", "hd_1_0", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.note("hd_0_1", "robot")
    # utility
    d.text("uT", 900, 290, 380, 24, "Utility of a decision (+ Gaussian noise, sd 0.1)", size=13, bold=True)
    d.table("u", 900, 318, [100, 140, 140], [["", "Favourable", "Unfavourable"],
                                             ["Accept", "+ gain (0.3 or 0.4)", "− loss (0.1 or 0.2)"],
                                             ["Reject", "− 0.10", "+ 0.01"]], h=26)
    # per-offer rules
    d.text("rT", 20, 400, 600, 24, "Offer rules (shared with the static customer)", size=13, bold=True)
    d.table("r", 20, 428, [200, 300, 150, 110], [
        ["Offer", "Favourable when the customer", "Static p(accept)<br>unfav. | fav.", "Gain | loss"],
        ["0 Send content re-engagement", "is active and listening less", "0.05 | 0.50", "0.3 | 0.1"],
        ["1 Reactivate dormant listener", "has a tenure of at least 365 days", "0.20 | 0.55", "0.4 | 0.2"],
        ["2 Trend recovery push", "listened on at least 3 days in December", "0.15 | 0.78", "0.4 | 0.2"],
        ["3 Completion booster", "listened on at least 2 days in January", "0.20 | 0.60", "0.3 | 0.1"],
        ["4 Listening intensifier", "listened on at least 2 days in January", "0.30 | 0.72", "0.3 | 0.1"]],
        h=28, aligns=["left", "left", "center", "center"])
    d.box("n1", 900, 450, 380, 70, "Training: one offer per episode, half favourable<br>and half unfavourable; "
                                   "then the policy is frozen<br>and plays the customer for the retention agent")
    return d


def training_pipeline() -> Diagram:
    """Fig. 4: sequential training and evaluation protocol."""
    d = Diagram("fig_training_pipeline", "Sequential training and evaluation")
    # stage 1
    d.box("s1", 20, 60, 330, 420)
    d.text("s1T", 30, 64, 310, 26, "Stage 1. Customer agent", size=13, bold=True)
    d.page("p1", 60, 120, "Customer pool<br>(manual payers)")
    d.agent("ca", 190, 100, "Customer agent<br>PPO", w=130, h=110)
    d.page("ck1", 230, 280, "Checkpoint,<br>frozen")
    d.edge("p1", "ca", "offers")
    d.edge("ca", "ck1", ortho=True)
    d.box("s1n", 40, 400, 290, 56, "Learns its utility on its own logs;<br>never sees the retention agent")
    # stage 2
    d.box("s2", 380, 60, 480, 420)
    d.text("s2T", 390, 64, 460, 26, "Stage 2. Retention agent (best response)", size=13, bold=True)
    d.box("st", 410, 110, 170, 56, "Static customer<br>fixed probabilities")
    d.box("ag", 410, 196, 170, 56, "Customer agent<br>(frozen, from stage 1)")
    d.agent("ra", 650, 110, "Retention agent<br>DQN or PPO", w=150, h=120)
    d.page("p2", 450, 290, "1,500 customers<br>80 % train | 20 % validation")
    d.box("es", 620, 280, 220, 80, "Validation every 250 episodes;<br>stop when it converges<br>or diverges; "
                                   "keep the best<br>of 3 configurations")
    d.box("s2n", 400, 400, 440, 56, "7 observation variants × 2 algorithms × 2 customers<br>× 5 seeds (110 to 114) = 140 checkpoints")
    d.edge("st", "ra", "partner", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge("ag", "ra", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge("ck1", "ag", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;", points=[(395, 312), (395, 224)])
    d.note("ra", "es")
    d.edge("p2", "ra", "episodes", ortho=True, extra="exitX=0.5;exitY=0;entryX=0.25;entryY=1;",
           points=[(475, 272), (687, 272)])
    # stage 3
    d.box("s3", 890, 60, 360, 420)
    d.text("s3T", 900, 64, 340, 26, "Stage 3. Evaluation", size=13, bold=True)
    d.page("p3", 925, 120, "5 held-out test pools<br>× 100 customers<br>(90 churners, 10 not)")
    d.table("ev", 1060, 110, [175], [["Compared on the same draws"], ["Random policy"], ["Cheapest valid offer (W1 rule)"],
                                     ["7 observation variants"], ["Cross-play: static ↔ agent"],
                                     ["Permutation of DL inputs"]], h=30, size=11)
    d.box("s3n", 910, 400, 320, 56, "Return, churn reduction, acceptance,<br>customer utility, action shares")
    d.edge("ra", "p3", "policies", ortho=True, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge("p3", "ev_0_0", ortho=True)
    d.note("ev_5_0", "s3n")
    return d


if __name__ == "__main__":
    for build in (system_overview, retention_observation, retention_networks, customer_agent,
                  training_pipeline):
        print(build().save())
