# JEV-Arena design

Course PROJECT-8: play latency-sensitive games with a Jev-style System-One
decision model plus Recursive Self-Learning (RSL). Everything runs locally on
an Apple-silicon Mac (tested: M4, 24 GB). No cloud API is required.

Python: `../.venv/bin/python` (3.11, numpy 2.3.4, torch 2.9.0 with MPS,
mlx-lm 0.28.3, matplotlib 3.10.7, pytest 8.4.2). Run everything from the
`jev-arena/` directory: `../.venv/bin/python -m pytest -q`.

## 1. Thesis

Software that acts in real time needs *typed decisions under a deadline*, not
paragraphs. A slow generalist (LLM, deep search) can be better per decision
but misses deadlines. A small System-One model (Jev) answers with
`choice/probabilities/confidence` in < 1 ms, and its competence can be grown by
RSL: it plays, a slower System-Two relabels the decisions it was unsure about,
it trains on its own outcomes, and a new generation is promoted only after a
paired, seed-matched gate.

## 2. Package layout (`jev_arena/`)

```
jev.py                 typed contract: Choice / Score / Noul, DecisionResult, DecisionEngine
games/base.py          Game / GameSession protocol (below)
games/tetris.py        real-time Tetris engine (10x20, 7-bag, gravity clock, lock)
games/tetris_features.py  afterstate features (Dellacherie/El-Tetris + Bertsekas)
games/backgammon.py    full backgammon rules (bar, bear-off, max-dice rule), blitz clock
games/bg_encoding.py   Tesauro 198-d encoding
engines/random_engine.py      uniform random baseline
engines/heuristic.py          Tetris: El-Tetris 1-ply; Backgammon: hand-written eval
engines/search.py             System-Two lookahead (Tetris 2-ply with preview; BG 1-ply + opponent dice expectimax 2-ply)
engines/local_jev.py          System-One neural engine (torch, CPU inference) for both games
engines/llm_mlx.py            System-Two local LLM via mlx-lm (Qwen2.5 1.5B / 7B 4-bit)
engines/remote_systemone.py   HTTP adapter for a TypeSafe/StartLux-style /v1/systemone endpoint
rsl/loop.py            generation loop: play -> relabel -> train -> paired gate -> promote
rsl/router.py          confidence/deadline gate + UCB bandit that learns the gate threshold
rsl/store.py           JSONL trajectory + generation registry (runs/<game>/<run_id>/...)
experiments/*.py       one script per experiment, writing results/*.json
viz/*.py               figures (results/*.json -> figures/*.png), board renderers, GIF
web/                   optional live viewer (stdlib http.server + canvas)
```

## 3. Game protocol (`games/base.py`)

```python
class GameSession:
    def legal_options(self) -> list[Option]   # Option(id:str, label:str, payload:Any)
    def observation(self) -> dict             # JSON-serialisable state for engines
    def step(self, option_id: str | None, latency_ms: float) -> StepInfo
    done: bool
    score: float                              # native score (Tetris lines, BG points)
    to_move: int                              # 0 / 1 (Tetris always 0)
```

`step` receives the *measured* decision latency. Real-time games advance their
simulated clock by that amount before the action is applied, so a slow engine
is penalised exactly as in a live game but runs are reproducible from
(seed, recorded latencies). `option_id=None` = deadline missed / no answer.

### Tetris real-time rules
- 10 wide x 20 visible (+2 hidden spawn rows), 7-bag randomizer with seed, one preview piece.
- Decision = placement Choice: (rotation, column) for the current piece, hard-drop semantics. Ids like `"r1x4"`.
- Gravity interval `g(level)` ms per row (NES-like: lvl0 800 ms, lvl5 383, lvl8 133, lvl9 100, lvl10 83, lvl13 67, lvl16 50, lvl19 33). Fixed-level mode for speed sweeps; progressive mode: level = start + lines//10.
- While the engine thinks for L ms the piece falls `floor(L / g)` rows from spawn (stops when it rests). Then the chosen placement is executed: rotate, then shift one column per input (input cost `input_ms` = 16.7 ms each; gravity keeps running during inputs). If the path collides at the current height the piece stops at the last reachable column and hard-drops there. If the piece has already rested longer than lock delay (500 ms) before the answer arrives, it locks where it is (no action applied). Missed / invalid answer -> piece drops where it is.
- Turn-based mode (`realtime=False`) ignores latency: measures pure decision quality.
- Episode ends on top-out or `max_pieces` (default 500). Score = lines cleared; also report NES points.

### Backgammon rules
- Standard 15 checkers, bar, bearing off, doubles = 4 moves, must play maximum number of dice; if only one die can be played, the higher one must be played when possible. No doubling cube. Gammon = 2, backgammon = 3 points.
- Options = distinct legal *afterstates* (deduplicated), id = canonical move string like `"24/18 13/11"`; label same.
- Blitz clock (`move_time_ms`, default 1000): if latency exceeds it the move is forfeited to a deterministic fallback (first option in canonical order). Turn-based mode ignores time.

## 4. Engines

All engines implement `DecisionEngine.decide(state, questions)` and must
always return a valid typed answer. Questions used by the games:

| game | key | primitive | meaning |
|---|---|---|---|
| tetris | `action` | Choice | placement for current piece |
| tetris | `danger` | Noul | "the game will top out within the next 30 pieces" |
| tetris | `health` | Score | stack health levels `["critical","poor","ok","good","excellent"]` |
| backgammon | `action` | Choice | move (afterstate) |
| backgammon | `win` | Noul | "the side to move wins this game" |
| backgammon | `outcome` | Score | `["lose_bg","lose_gammon","lose","win","win_gammon","win_bg"]` |

Engines that cannot answer a head natively (random, LLM) return a neutral
answer and set `meta["native"]=False` for it.

- **LocalJev** (System One): per-game torch model. Tetris: MLP over afterstate
  features (+ preview piece one-hot) -> scalar utility; Choice = softmax over
  options with learned temperature; extra heads for danger/health from the
  current board. Backgammon: TD-Gammon style net (198 -> 80 -> 5 outcome
  probabilities); Choice = softmax over afterstate equities; Noul `win`,
  Score `outcome` from the same head. CPU inference, batch all options in one
  forward pass, target < 1 ms median.
- **Search** (System Two): Tetris = 2-ply over current+preview with El-Tetris
  leaf evaluation (or a supplied value fn). Backgammon = 2-ply expectimax over
  21 opponent rolls using a supplied evaluator. Returns probabilities via
  softmax of its scores.
- **LLM** (System Two, local): mlx-lm, Qwen2.5-1.5B/7B-Instruct-4bit, prompt =
  rules digest + ASCII board + numbered options, greedy decode, max ~8 tokens,
  parse an integer. Parse failure -> `choice=None`, `meta.parse_ok=False`.
  Probabilities: softmax over the first-token logits of the option numbers when
  available, else one-hot. Report real wall-clock latency.
- **RemoteSystemOne**: posts `{"state":..., "questions":{key:{type, instructions, criteria}}}`
  to `$SYSTEMONE_URL`; key from `$SYSTEMONE_API_KEY_FILE`. Not required for experiments; unit-tested with a mock server.

## 5. RSL

Generation loop (`rsl/loop.py`), per game:

1. **Play**: champion Jev_g plays N seeded episodes (temperature sampling for
   exploration), logging observation, options, probabilities, confidence.
2. **Relabel (System Two teaches)**: the decisions with lowest confidence
   (bottom q%) and a random sample of the rest are relabelled by the Search
   engine (DAgger-style: states come from Jev's own distribution).
3. **Self-outcome learning**: Tetris afterstate TD(0)/MC targets from the
   logged trajectories (lines + survival); Backgammon TD(lambda) self-play.
4. **Train** candidate Jev_{g+1} = listwise cross-entropy to teacher +
   value/outcome losses, warm-started from Jev_g.
5. **Paired gate**: candidate vs champion on identical seeds (Tetris: same
   piece sequences; Backgammon: same dice, swapped colours). Promote only if
   the mean paired difference is positive with a one-sided bootstrap/sign test
   p < 0.05. Registry records every generation, its metrics and hashes.

`rsl/router.py`: deadline-aware gate. If Jev confidence < tau **and** the
remaining time before lock/deadline exceeds the System-Two expected latency,
escalate; else act on Jev. tau is chosen per episode by a UCB1 bandit over
tau in {0, 0.2, 0.4, 0.6, 0.8, 1.01} with reward = episode score (normalised),
mirroring the HW1/HW2 ModelRouter RSL (quality vs latency trade-off).

## 6. Experiments (results/*.json, figures/*.png)

- E1 latency: per-decision latency distribution of every engine on both games (M4).
- E2 real-time Tetris: lines vs fixed gravity level {0,5,8,10,13,16,19} for Random / El-Tetris / Search / Jev(final) / LLM-1.5B / LLM-7B (LLM with fewer seeds), same seeds.
- E3 RSL curves: per generation, Tetris lines (turn-based and real-time), Backgammon win rate vs Random and vs Heuristic, promotion decisions, escalation rate.
- E4 calibration: reliability of Choice confidence vs agreement with System Two; Noul danger/win calibration (Brier, ECE).
- E5 router: tau sweep and bandit trajectory: score vs System-Two call rate vs latency.
- E6 Backgammon blitz: Jev vs LLM / Search under move clocks {250, 1000, inf} ms.
- E7 LLM interface cost: parse-failure rate, invalid choices, latency of free-text decisions vs typed Jev answers.

All randomness seeded; every result file records seeds, engine names, model
hashes and git-free config so the report can cite exact numbers.
