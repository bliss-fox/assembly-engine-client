#pragma once
/**
 * Purified in-memory OndselSolver C++20 extensions (from ondsel_symmetry.h, phase_belt.hpp, phase_screw.hpp).
 * Linked dynamically against LGPL-2.1 OndselSolver inside `asm_kernel.pyd` (zero FreeCAD / zero stdin/stdout IPC).
 */

#ifdef ASM_KERNEL_HAS_ONDSEL

#include <ASMTAssembly.h>
#include <ASMTGearJoint.h>
#include <ASMTJoint.h>
#include <ASMTLimit.h>
#include <ASMTMarker.h>
#include <ASMTScrewJoint.h>
#include <CREATE.h>
#include <Constraint.h>
#include <DirectionCosineConstraintIqcJqc.h>
#include <EndFramec.h>
#include <GearJoint.h>
#include <Joint.h>
#include <LimitIJ.h>
#include <ScrewJoint.h>
#include <System.h>
#include <TranslationConstraintIJ.h>
#include <Units.h>

#include <memory>
#include <string>
#include <vector>

namespace MbD {

// Monotonic cosine bound on unsigned angle between two normals on [0, pi].
class NormalAngleLimit : public LimitIJ {
public:
    void initializeGlobally() override {
        if (constraints->empty()) {
            auto eq = CREATE<DirectionCosineConstraintIqcJqc>::ConstraintWith(frmI, frmJ, 2, 2);
            eq->setConstant(limit);
            addConstraint(eq);
            root()->hasChanged = true;
        } else {
            LimitIJ::initializeGlobally();
        }
    }
};

class ASMTNormalAngleLimit : public ASMTLimit {
public:
    std::shared_ptr<ItemIJ> mbdClassNew() override {
        auto lim = std::make_shared<NormalAngleLimit>();
        lim->initialize();
        return lim;
    }
};

// Three-marker scalar plane centering equation: dot(nC, pA - pC) + dot(nC, pB - pC) = offset.
class CenteringConstraint : public Constraint {
public:
    std::vector<std::shared_ptr<TranslationConstraintIJ>> terms;

    CenteringConstraint(
        EndFrmsptr center,
        EndFrmsptr first,
        EndFrmsptr second,
        EndFrmsptr secondCenter,
        double offset
    ) {
        terms = {
            TranslationConstraintIJ::With(center, first, 2),
            TranslationConstraintIJ::With(secondCenter ? secondCenter : center, second, 2),
        };
        terms[0]->setConstant(offset);
        for (auto& t : terms) {
            t->owner = this;
        }
    }

    std::string constraintSpec() override { return "ThreeMarkerPlaneCentering"; }
    ConstraintType type() override { return displacement; }
    void initializeLocally() override { for (auto& t : terms) t->initializeLocally(); }
    void initializeGlobally() override { for (auto& t : terms) t->initializeGlobally(); }
    void postInput() override { for (auto& t : terms) t->postInput(); Constraint::postInput(); }
    void prePosIC() override { for (auto& t : terms) t->prePosIC(); Constraint::prePosIC(); }
    void postPosICIteration() override {
        for (auto& t : terms) t->postPosICIteration();
        calcPostDynCorrectorIteration();
    }
    void calcPostDynCorrectorIteration() override {
        aG = 0.0;
        for (auto& t : terms) {
            t->calcPostDynCorrectorIteration();
            aG += t->aG;
        }
    }
    void useEquationNumbers() override { for (auto& t : terms) { t->iG = iG; t->useEquationNumbers(); } }
    void synchronize() { for (auto& t : terms) { t->iG = iG; t->lam = lam; } }
    void fillPosICError(FColDsptr col) override { synchronize(); for (auto& t : terms) t->fillPosICError(col); }
    void fillPosICJacob(SpMatDsptr mat) override { synchronize(); for (auto& t : terms) t->fillPosICJacob(mat); }
    void fillPosKineJacob(SpMatDsptr mat) override { synchronize(); for (auto& t : terms) t->fillPosKineJacob(mat); }
    void preVelIC() override { for (auto& t : terms) t->preVelIC(); }
    void fillVelICJacob(SpMatDsptr mat) override { synchronize(); for (auto& t : terms) t->fillVelICJacob(mat); }
    void preAccIC() override { for (auto& t : terms) t->preAccIC(); Constraint::preAccIC(); }
    void fillAccICIterError(FColDsptr col) override { synchronize(); for (auto& t : terms) t->fillAccICIterError(col); }
};

class CenteringJoint : public Joint {
public:
    EndFrmsptr center;
    EndFrmsptr secondCenter;
    double offset = 0.0;

    void initializeGlobally() override {
        if (constraints->empty()) {
            auto eq = std::make_shared<CenteringConstraint>(center, frmI, frmJ, secondCenter, offset);
            eq->initialize();
            addConstraint(eq);
            root()->hasChanged = true;
        } else {
            Joint::initializeGlobally();
        }
    }
};

class ASMTCenteringJoint : public ASMTJoint {
public:
    std::string markerCenter;
    std::string markerNegativeCenter;
    double offset = 0.0;

    std::shared_ptr<ItemIJ> mbdClassNew() override {
        auto j = std::make_shared<CenteringJoint>();
        j->initialize();
        return j;
    }

    void createMbD(std::shared_ptr<System> system, std::shared_ptr<Units> units) override {
        ASMTJoint::createMbD(system, units);
        auto j = std::static_pointer_cast<CenteringJoint>(mbdObject);
        j->center = std::static_pointer_cast<EndFramec>(root()->markerAt(markerCenter)->mbdObject);
        j->offset = offset / units->length;
        if (!markerNegativeCenter.empty()) {
            j->secondCenter = std::static_pointer_cast<EndFramec>(
                root()->markerAt(markerNegativeCenter)->mbdObject
            );
        }
    }
};

// Explicit phase-preserving timing-belt / gear coupling (theta_b - ratio * theta_a = phaseConstant).
class PhaseOpenBelt : public GearJoint {
public:
    double phaseConstant = 0.0;
    void initializeGlobally() override {
        const bool first = constraints->empty();
        GearJoint::initializeGlobally();
        if (first) {
            for (const auto& eq : *constraints) {
                eq->setConstant(phaseConstant);
            }
        }
    }
};

class ExplicitASMTOpenBelt : public ASMTGearJoint {
public:
    double phaseConstant = 0.0;
    std::shared_ptr<ItemIJ> mbdClassNew() override {
        auto j = CREATE<PhaseOpenBelt>::With();
        j->phaseConstant = phaseConstant;
        return j;
    }
};

// Explicit phase-preserving ballscrew coupling (s - (lead / 2pi) * theta = fixedConstant).
class PhaseScrew : public ScrewJoint {
public:
    double fixedConstant = 0.0;
    void initializeGlobally() override {
        const bool first = constraints->empty();
        ScrewJoint::initializeGlobally();
        if (first) {
            for (const auto& c : *constraints) {
                c->setConstant(fixedConstant);
            }
        }
    }
};

class ExplicitASMTPhaseScrew : public ASMTScrewJoint {
public:
    double fixedConstant = 0.0;
    std::shared_ptr<ItemIJ> mbdClassNew() override {
        auto j = CREATE<PhaseScrew>::With();
        j->fixedConstant = fixedConstant;
        return j;
    }
};

} // namespace MbD

#endif // ASM_KERNEL_HAS_ONDSEL
