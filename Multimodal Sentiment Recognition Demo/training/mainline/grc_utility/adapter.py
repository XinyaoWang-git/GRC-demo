"""Teacher-preserving residual correction with a utility verifier.

The teacher model is a frozen MASC classifier. A residual adapter proposes a
correction direction in logit space, and a three-state reliability gate fitted
on teacher-error evidence scales how much of that direction to apply, so the
teacher decision is preserved unless the two
modules agree to move it. Both modules read only the target-scoped
representation, which is why the same interface attaches to backbones with
different internal structure.

Notation follows Section 1 of the paper draft.

    h        target-scoped representation produced by the frozen teacher
    z^t      teacher logits, the frozen task head applied to h
    delta    correction direction proposed by the adapter
    g        gate produced by the utility verifier
    z^s      student logits, z^s = z^t + g * delta
"""

import torch
import torch.nn.functional as F

# Utility states, in the order used by the three-way head.
STATE_NAMES = ("trust", "uncertain", "repair")


class TeacherPreservingEvidenceAdapter(torch.nn.Module):
    """Residual head wrapped around the frozen teacher classifier.

    ``base`` is the teacher task head. It stays a submodule so the teacher
    logits are available without a second forward pass, and so that a teacher
    checkpoint loads into ``classifier.base.*`` after key remapping.

    The correction branch is a rank-``hidden_dim`` bottleneck whose output
    layer is zero-initialized. At initialization ``delta`` is therefore zero
    for every input and the student reproduces the teacher exactly.

    ``ablation`` supports the controls used in the paper. ``no_utility``
    removes the verifier and keeps the learned scalar gate. ``pr_only`` keeps
    the verifier and drops the scalar, so the gate is the repair probability
    alone. ``wo_tce`` keeps the verifier and the gate but removes the
    correction direction, so the repair probability has no path to the
    prediction. ``wo_gating`` keeps the correction but applies it
    unconditionally at full strength.

    ``sg`` is the same forward pass as ``full`` with the verifier output
    detached before it enters the gate, so the task loss reaches the verifier
    only through the auxiliary utility loss. It exists to test whether the
    gradient returned by the gate is what costs the verifier its calibration.

    ``sg_cal`` adds a constant offset to the repair logit before the softmax
    that feeds the gate, still detached from the task loss. An offset on one
    logit preserves the ranking, so the detector keeps the calibration ``sg``
    recovers, while the repair probability moves into a range where the gate
    can use it. The offset is applied only on the gate path, so the utility
    loss and the reported verification probability are unchanged.
    """

    ABLATIONS = ("full", "no_utility", "pr_only", "sg", "sg_cal", "wo_tce", "wo_gating")

    def __init__(self, base, input_dim, hidden_dim=96, gate_bias=-1.5, ablation="full", repair_bias=0.0):
        super().__init__()
        if ablation not in self.ABLATIONS:
            raise ValueError("unknown ablation: " + ablation)
        self.base = base
        self.ablation = ablation
        self.repair_bias = float(repair_bias)
        self.norm = torch.nn.LayerNorm(input_dim)
        self.down = torch.nn.Linear(input_dim, hidden_dim)
        self.up = torch.nn.Linear(hidden_dim, 3)
        self.gate_norm = torch.nn.LayerNorm(input_dim)
        self.gate = torch.nn.Linear(input_dim, 1)
        # The gate multiplies the repair probability only when a verifier exists.
        self.use_utility = ablation != "no_utility"
        if self.use_utility:
            self.utility_head = torch.nn.Sequential(
                torch.nn.LayerNorm(input_dim), torch.nn.Linear(input_dim, 3)
            )
        else:
            self.utility_head = None
        torch.nn.init.zeros_(self.up.weight)
        torch.nn.init.zeros_(self.up.bias)
        torch.nn.init.constant_(self.gate.bias, gate_bias)
        # Captured during forward for the auxiliary losses. Call begin_capture()
        # before each optimization step so the lists stay aligned with the batch.
        self.teacher_logits = []
        self.student_logits = []
        self.utility_logits = []

    def begin_capture(self):
        self.teacher_logits = []
        self.student_logits = []
        self.utility_logits = []

    def forward(self, x):
        teacher = self.base(x)
        delta = self.up(F.gelu(self.down(self.norm(x))))
        gate = torch.sigmoid(self.gate(self.gate_norm(x)))
        if self.use_utility:
            utility = self.utility_head(x)
            repair_prob = torch.softmax(utility, dim=-1)[:, 2:3]
            if self.ablation in ("sg", "sg_cal"):
                if self.ablation == "sg_cal":
                    offset = utility.new_zeros(utility.shape)
                    offset[:, 2] = self.repair_bias
                    repair_prob = torch.softmax(utility + offset, dim=-1)[:, 2:3]
                # Same value, no path from the task loss. The verifier is then
                # trained by the utility loss alone, which is the state it is in
                # when it is measured as a detector but not used as a gate.
                repair_prob = repair_prob.detach()
            gate = gate * repair_prob
            self.utility_logits.append(utility)
        if self.ablation == "pr_only":
            # The gate reads the verifier alone; the scalar confidence is unused.
            gate = torch.softmax(self.utility_head(x), dim=-1)[:, 2:3]
        if self.ablation == "wo_tce":
            delta = torch.zeros_like(delta)
        elif self.ablation == "wo_gating":
            gate = torch.ones_like(gate)
        student = teacher + gate * delta
        self.teacher_logits.append(teacher.detach())
        self.student_logits.append(student)
        return student

    def adapter_parameters(self):
        """Trainable parameters, i.e. everything except the frozen teacher head."""
        return [p for n, p in self.named_parameters() if not n.startswith("base.")]


def utility_targets(teacher_logits, labels, uncertain_margin=0.20):
    """Derive trust, uncertain, and repair targets from the frozen teacher.

    An instance the teacher classifies incorrectly is labelled repair. An
    instance the teacher classifies correctly with a top-two probability margin
    below ``uncertain_margin`` is labelled uncertain. Everything else is trust.

    The labels come from the teacher's behaviour on training data, so the
    verifier needs no annotation beyond the task label the teacher was trained
    with.
    """
    probs = torch.softmax(teacher_logits.detach(), dim=-1)
    top = probs.topk(2, dim=-1).values
    pred = probs.argmax(-1)
    margin = top[:, 0] - top[:, 1]
    return torch.where(
        pred.ne(labels),
        torch.full_like(labels, 2),
        torch.where(
            margin.lt(float(uncertain_margin)),
            torch.full_like(labels, 1),
            torch.zeros_like(labels),
        ),
    )
