---
title: Decisions log
summary: Decisions the team has made and why, so they are not reopened by accident. New decisions are appended at the end.
---

# Decisions

Each entry: the decision, the reason, and alternatives considered. A decision can be revisited, but say so
explicitly and record the new decision.

- **2026-10 · Start from Wu et al. (RTV).** Only reviewed method that already runs in real time with a small network
  and fits a 16 GB GPU; code and weights public. LiveVVT rejected as a base: about 20 GB peak memory.
- **2026-10-28 · Learn from upstream, work in the fork.** Tutoring notes describe upstream commit `dd165d5`; our
  changes are tracked separately so they are never confused with the original.
- **2026-11 · Framing: generalise across customers and across garments.** Body-map and shared-backbone directions are
  both main contributions; isolation and baseline fixes support them. The specific methods (M1 to M5) are
  recommendations, open to better alternatives.
- **2026-11 · Speed is a constraint, not a gap.** Any change must add little or no inference cost.
- **2026-11 · Face recognition rejected for per-frame person selection.** Face hidden when turning, extra cost,
  biometric privacy. Possible only as a one-time session login.
- **2026-11 · Record our own data.** No public dataset has customers in their own loose clothing or store scenes.
- **2026-11-19 · Cloud GPU requested.** A100 80 GB class through Dr. Noha to the Office of the Dean, no price or hours
  stated. Large training waits for it; local 16 GB GPU used for everything else meanwhile.

## Log

<!-- record_decision appends dated entries below this line -->

### 2026-11-28 · Anti-filter round 1: retrain the brown hoodie twice, as baseline A and improved B
- Reason: User approved retraining A and B on 2026-11-28. The existing checkpoint (EXP-002) saw all 1858 frames, so it cannot give held-out numbers. A = current fork; B = A + mask L1 loss + LPIPS loss. Work goes on branch exp/antifilter in worktree ../RTV-antifilter. Proposed by Claude, not individually confirmed: from scratch, same new seed and frames for both, 50 + 50 epochs, held-out blocks with gaps spread through the recording (departs from the 'last chunk' rule in metrics.md), each loss behind a flag that is off by default, fork behaviour kept as default. No long run may start before the user approves its exact command, time and disk need.
- Alternatives considered: Keep existing A (videos only, no held-out numbers); new recording of the same hoodie; videos and user study only.

### 2026-12-14 · All work is consolidated onto one branch, main, in one folder (/home/miraia/MRAIA/RTV). main was fast-forwarded to exp/antifilter (fdbcb33), which already contained the old main and garment/brown-hood [truncated]
- Reason: The team had lost track of where work lived. The mraia server reads the knowledge folder of whichever checkout Claude runs in (mraia_mcp/server.py:26), so with two worktrees the Nov 28-30 findings went to RTV (uncommitted, on no branch) while EXP-003 to EXP-009 went to RTV-antifilter. One branch and one folder prevent the split. The October branches only held early DroidCam/GLFW versions that main replaced with --camera, --rotate, --lock_camera and the GLFW fallback; the only pieces not on main are profile_demos.py and demo.py --camera. Garment removal is untested and written against October code. User approved on 2026-12-14.
- Alternatives considered: Stop main at the tested mirror (58a22e3, guest-demo) and keep the anti-filter work only as an archive: rejected because every anti-filter flag is off by default. Port garment removal now: deferred, it needs rework against the current VITON/viton_upperbody.py.
