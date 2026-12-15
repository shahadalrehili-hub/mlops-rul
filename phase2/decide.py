import numpy as np

from common import C, DE

REF = dict(K=DE.K, H=DE.H, share=DE.SHARE, count="engine", evidence="historical", W=None)


def overlap(a, b):
    return len(a & b) / max(len(a), len(b)) if a and b else 0.0


class Flex:
    def __init__(self, sensors, K=DE.K, H=DE.H, share=DE.SHARE, count="engine", evidence="historical", W=None):
        self.sensors = list(sensors)
        self.sym = [C.SYM[s] for s in self.sensors]
        self.K, self.H, self.share = K, H, share
        self.count, self.evidence, self.W = count, evidence, W

    def _names(self, cols):
        return [f"{self.sensors[j]} ({self.sym[j]})" for j in cols]

    def _units(self, c):
        rows = c["rows"]
        unit, step = rows.unit.to_numpy(), rows.step.to_numpy()
        out = {}
        for u in np.unique(unit):
            idx = np.where(unit == u)[0]
            out[int(u)] = idx[np.argsort(step[idx], kind="stable")]
        return out, step

    def changed(self, c, units=None, step=None):
        if units is None:
            units, step = self._units(c)
        F, res = c["F"], c["res"]
        n = F.sum(1)
        H, K = self.H, self.K
        out = []
        for u, idx in units.items():
            big = n[idx] > K
            i = next((i for i in range(H, len(idx)) if big[i - H:i + 1].all()), None)
            if i is not None:
                sens = np.where(F[idx[i]])[0]
                sign = np.sign(res[idx[i - H:i + 1]][:, sens].mean(0))
                out.append((int(step[idx[i]]), int(u), frozenset(zip(sens.tolist(), sign.astype(int).tolist()))))
        return sorted(out)

    def _eng(self, c):
        e = c["engines"].set_index("unit")
        return e.source_id.to_dict(), e.entry_step.to_dict(), e.exit_step.to_dict()

    def _keep(self, at, b_step, b_unit, entry, exit_):
        if self.evidence == "historical":
            return True
        if self.evidence == "active":
            return entry[b_unit] <= at <= exit_[b_unit]
        if self.evidence == "window":
            return at - self.W <= b_step <= at + self.W
        raise ValueError(self.evidence)

    def _size(self, members, src):
        if self.count == "engine":
            return len(members)
        if self.count == "source":
            return len({src[u] for u in members})
        raise ValueError(self.count)

    def agreement(self, sig, at, pool, src, entry, exit_):
        members = [u for s, u, b in pool if overlap(sig, b) >= self.share and self._keep(at, s, u, entry, exit_)]
        return self._size(members, src)

    def similar_group(self, c, changed=None):
        changed = self.changed(c) if changed is None else changed
        src, entry, exit_ = self._eng(c)
        return max((self.agreement(a, s, changed, src, entry, exit_) for s, _, a in changed), default=0)

    def calibrate_R(self, cal):
        return max(DE.R, max(self.similar_group(c) for c in cal) + 1)

    def events(self, c, R):
        units, step = self._units(c)
        F = c["F"]
        n = F.sum(1)
        eng = c["engines"].set_index("unit")
        src, entry, exit_ = self._eng(c)
        H, K = self.H, self.K
        ev = []
        for u, idx in units.items():
            nn = n[idx]
            ok = (nn >= 1) & (nn <= K)
            i = next((i for i in range(H, len(nn)) if ok[i - H:i + 1].all()), None)
            if i is not None:
                ev.append(dict(step=int(step[idx[i]]), action="RECALIBRATE", engine=u, joined=int(step[idx[0]]),
                               after=bool(eng.after[u]), fault=eng.fault[u],
                               sensors=self._names(np.where(F[idx[i]])[0])))
        changed = self.changed(c, units, step)
        retrain, pattern = None, None
        for k, (s, u, sig) in enumerate(changed):
            if self.agreement(sig, s, changed[:k + 1], src, entry, exit_) >= R:
                retrain, pattern = s, sig
                ev.append(dict(step=s, action="RETRAIN", reason=f"{R} engines changed the same way (more than {K} sensors)",
                               sensors=self._names([j for j, _ in sorted(sig)])))
                break
        for s, u, sig in changed:
            if retrain is None or s < retrain or overlap(sig, pattern) < self.share:
                ev.append(dict(step=s, action="INSPECT ENGINE", engine=u, joined=int(eng.entry_step[u]),
                               after=bool(eng.after[u]), fault=eng.fault[u],
                               sensors=self._names([j for j, _ in sorted(sig)])))
        psi = c["alarms"].get(("PSI on residuals", "none needed"), [])
        if psi:
            ev.append(dict(step=int(psi[0]), action="INVESTIGATE", reason="fleet data changed (PSI on twin residuals)"))
        ddm = c["alarms"].get(("DDM", "delayed, per engine"), [])
        if ddm:
            ev.append(dict(step=int(ddm[0]), action="harm_confirmed", reason="DDM on engine errors (labels at failure)"))
        return sorted(ev, key=lambda e: e["step"])
