"""L2 Constraint Graph Consolidation & Rigid-Cluster Pre-Reduction.

Upgrades the acyclic rigid-group reduction pattern into a general pre-processor that:
1. Consolidates M1 `AssemblyMate`s and explicit L2 `KinematicJoint`s & `KinematicCoupling`s;
2. Identifies grounded vs moving bodies and collapses pure rigid-link clusters (while keeping
   flexible subassemblies uncollapsed and retaining closed-loop / redundant links for QR/SVD analysis).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..domain.kinematics import KinematicCoupling, KinematicJoint
from ..domain.math3d import Transform3D, compose_transform, invert_transform
from ..domain.scene_graph import AssemblyDocument


@dataclass
class RigidClusterReport:
    cluster_heads: dict[str, list[str]]  # head_instance_id -> member instance_ids
    eliminated_rigid_joint_ids: list[str]
    grounded_instance_ids: list[str]
    moving_instance_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_heads": {k: list(v) for k, v in self.cluster_heads.items()},
            "eliminated_rigid_joint_ids": list(self.eliminated_rigid_joint_ids),
            "grounded_instance_ids": list(self.grounded_instance_ids),
            "moving_instance_ids": list(self.moving_instance_ids),
        }


@dataclass
class CompiledConstraintSystem:
    """Canonical L2 constraint system compiled from AssemblyDocument."""

    grounded_ids: set[str]
    moving_ids: list[str]
    joints: list[KinematicJoint]
    couplings: list[KinematicCoupling]
    rigid_followers: dict[str, tuple[str, Transform3D]] = field(default_factory=dict)
    cluster_report: RigidClusterReport | None = None


def compile_constraint_system(
    doc: AssemblyDocument,
    *,
    collapse_rigid_clusters: bool = True,
) -> CompiledConstraintSystem:
    """Compile active joints, mates, and couplings into a unified L2 constraint graph."""
    # Start with explicit L2 kinematic joints
    joints: list[KinematicJoint] = [j for j in doc.kinematic_joints.values() if j.enabled]
    explicit_pairs = {
        (j.parent_instance_id, j.parent_port_uuid, j.child_instance_id, j.child_port_uuid)
        for j in joints
    }

    # Promote M1 AssemblyMates that aren't already represented as explicit KinematicJoints
    for mate in doc.mates.values():
        if mate.health == "broken":
            continue
        key = (
            mate.parent_instance_id,
            mate.parent_port_uuid,
            mate.child_instance_id,
            mate.child_port_uuid,
        )
        if key in explicit_pairs:
            continue
        jtype = mate.mate_kind
        if jtype == "fixed":
            jtype = "relative_fixed"
        elif jtype not in ("relative_fixed", "coincident", "coaxial", "cylindrical", "revolute", "prismatic"):
            jtype = "coincident"
        joints.append(
            KinematicJoint(
                joint_id=f"mate-jnt:{mate.mate_id}",
                joint_type=jtype,
                parent_instance_id=mate.parent_instance_id,
                parent_port_uuid=mate.parent_port_uuid,
                child_instance_id=mate.child_instance_id,
                child_port_uuid=mate.child_port_uuid,
                label=f"Mate {mate.child_instance_id} -> {mate.parent_instance_id}",
                flipped=mate.flipped,
                step_rotation_deg=mate.step_rotation_deg,
                axial_offset_mm=mate.axial_offset_mm,
            )
        )

    couplings = [c for c in doc.couplings.values() if c.enabled]

    # Collect physical bodies participating in kinematics (skip hidden parts; auto-fasteners follow their host!)
    all_instances = {
        iid: inst
        for iid, inst in doc.instances.items()
        if inst.visible
    }
    grounded_ids: set[str] = {
        iid for iid, inst in all_instances.items() if inst.fixed and inst.owner_modifier_id is None
    }
    for j in joints:
        if j.joint_type == "fixed":
            grounded_ids.add(j.child_instance_id)

    # Identify auto-fasteners anchored to their host part so they move rigidly with the host!
    rigid_followers: dict[str, tuple[str, Transform3D]] = {}
    mod_to_host: dict[str, str] = {}
    for iid, inst in all_instances.items():
        if inst.owner_modifier_id is not None:
            continue
        defn = doc.definitions.get(inst.definition_id)
        if not defn:
            continue
        for mod in defn.modifiers:
            mod_to_host[mod.op_id] = iid

    for iid, inst in all_instances.items():
        if inst.owner_modifier_id is not None:
            # Prefer explicit owner_instance_id (handles multiple instances sharing the same PartDefinition!)
            host_id = inst.owner_instance_id or mod_to_host.get(inst.owner_modifier_id)
            if host_id and host_id in all_instances:
                rel = compose_transform(invert_transform(all_instances[host_id].transform), inst.transform)
                rigid_followers[iid] = (host_id, rel)

    # Optional acyclic rigid cluster collapse for non-flexible relative_fixed trees
    eliminated_rigid_ids: list[str] = []
    cluster_heads: dict[str, list[str]] = {}

    # Track instances referenced by joints/couplings so we only collapse pure single-edge rigid trees
    joint_degrees: dict[str, int] = {iid: 0 for iid in all_instances if iid not in rigid_followers}
    for j in joints:
        if j.parent_instance_id in joint_degrees:
            joint_degrees[j.parent_instance_id] += 1
        if j.child_instance_id in joint_degrees:
            joint_degrees[j.child_instance_id] += 1

    active_joints: list[KinematicJoint] = []
    if collapse_rigid_clusters:
        # Collapse leaf rigid attachments that only connect to one parent via relative_fixed (non-loop)
        # Closed-loop rigid links stay active so QR/SVD virtual-constraint reduction inspects them accurately!
        adj_rigid: dict[str, list[tuple[str, KinematicJoint]]] = {
            iid: [] for iid in all_instances if iid not in rigid_followers
        }
        for j in joints:
            if j.joint_type == "relative_fixed" and j.parent_instance_id in adj_rigid and j.child_instance_id in adj_rigid:
                adj_rigid[j.parent_instance_id].append((j.child_instance_id, j))
                adj_rigid[j.child_instance_id].append((j.parent_instance_id, j))

        collapsed: set[str] = set()
        for j in joints:
            if (
                j.joint_type == "relative_fixed"
                and j.child_instance_id not in grounded_ids
                and not all_instances[j.child_instance_id].flexible_subassembly
                and joint_degrees.get(j.child_instance_id, 0) == 1
                and j.child_instance_id not in collapsed
            ):
                p_inst = all_instances[j.parent_instance_id]
                c_inst = all_instances[j.child_instance_id]
                rel = compose_transform(invert_transform(p_inst.transform), c_inst.transform)
                rigid_followers[j.child_instance_id] = (j.parent_instance_id, rel)
                collapsed.add(j.child_instance_id)
                eliminated_rigid_ids.append(j.joint_id)
                cluster_heads.setdefault(j.parent_instance_id, [j.parent_instance_id]).append(
                    j.child_instance_id
                )
            else:
                active_joints.append(j)
    else:
        active_joints = list(joints)

    # Resolve transitive follower chains (e.g. fastener -> collapsed carriage -> moving bridge)
    for follower_id in list(rigid_followers.keys()):
        host_id, rel = rigid_followers[follower_id]
        visited = {follower_id}
        while host_id in rigid_followers and host_id not in visited:
            visited.add(host_id)
            next_host, next_rel = rigid_followers[host_id]
            rel = compose_transform(next_rel, rel)
            host_id = next_host
        rigid_followers[follower_id] = (host_id, rel)

    # Active moving bodies: visible, not grounded, not a rigid follower, and involved in at least one active joint
    active_joint_bodies: set[str] = set()
    for j in active_joints:
        active_joint_bodies.add(j.parent_instance_id)
        active_joint_bodies.add(j.child_instance_id)
        if j.center_instance_id:
            active_joint_bodies.add(j.center_instance_id)

    moving_ids = sorted(
        iid
        for iid in all_instances
        if iid not in grounded_ids and iid not in rigid_followers and iid in active_joint_bodies
    )

    report = RigidClusterReport(
        cluster_heads=cluster_heads,
        eliminated_rigid_joint_ids=eliminated_rigid_ids,
        grounded_instance_ids=sorted(grounded_ids),
        moving_instance_ids=moving_ids,
    )
    return CompiledConstraintSystem(
        grounded_ids=grounded_ids,
        moving_ids=moving_ids,
        joints=active_joints,
        couplings=couplings,
        rigid_followers=rigid_followers,
        cluster_report=report,
    )
