// Permanent C++ round-trip test for UI parameter parsing & MPM 3D solver setters.
#include <cassert>
#include <cmath>
#include <iostream>
#include <nlohmann/json.hpp>
#include "services/SolverState.hpp"
#include "mpm_solver_3d_cuda.hpp"
#include "mpm_solver_3d.hpp"

int main() {
    using json = nlohmann::json;

    // 1. get_json_bool handles booleans, ints, and UI strings ('Enabled'/'Disabled'/'on'/'off')
    {
        json j = {
            {"b_true", true},
            {"b_false", false},
            {"s_en", "Enabled"},
            {"s_dis", "Disabled"},
            {"s_on", "on"},
            {"s_off", "off"},
            {"i_one", 1},
            {"i_zero", 0}
        };
        assert(get_json_bool(j, "b_true", false) == true);
        assert(get_json_bool(j, "b_false", true) == false);
        assert(get_json_bool(j, "s_en", false) == true);
        assert(get_json_bool(j, "s_dis", true) == false);
        assert(get_json_bool(j, "s_on", false) == true);
        assert(get_json_bool(j, "s_off", true) == false);
        assert(get_json_bool(j, "i_one", false) == true);
        assert(get_json_bool(j, "i_zero", true) == false);
        assert(get_json_bool(j, "missing", true) == true);
        assert(get_json_bool(j, "missing", false) == false);
    }

    // 2. MPMSolver3DCUDA host-side configuration getters match every setter
    {
        Blast::MPMSolver3DCUDA cuda_solver;
        cuda_solver.setTransferScheme(Blast::MPMTransferScheme::GIMP);
        assert(cuda_solver.getTransferScheme() == Blast::MPMTransferScheme::GIMP);

        cuda_solver.setVelocityScheme(Blast::MPMVelocityScheme::FLIP);
        cuda_solver.setFlipBlend(0.85f);
        assert(cuda_solver.getVelocityScheme() == Blast::MPMVelocityScheme::FLIP);

        cuda_solver.setTimeScheme(Blast::MPMTimeIntegrationScheme::RK2);
        assert(cuda_solver.getTimeScheme() == Blast::MPMTimeIntegrationScheme::RK2);

        cuda_solver.setSmoothPlasticStrain(false);
        assert(cuda_solver.getSmoothPlasticStrain() == false);

        cuda_solver.setNonlocalRadius(-1.0f);
        assert(cuda_solver.getNonlocalRadius() == 0.0f);
        cuda_solver.setNonlocalRadius(0.015f);
        assert(std::abs(cuda_solver.getNonlocalRadius() - 0.015f) < 1e-6f);

        cuda_solver.setCrackSplitting(true);
        assert(cuda_solver.getEnableCrackSplitting() == true);
        assert(cuda_solver.hasAnyCrackSplittingEnabled() == true);
        cuda_solver.setCrackSplitting(false);
        assert(cuda_solver.getEnableCrackSplitting() == false);

        cuda_solver.setFormulation(Blast::MPMFormulation::TotalLagrangian);
        assert(cuda_solver.getFormulation() == Blast::MPMFormulation::TotalLagrangian);

        cuda_solver.setContactMethod(Blast::MPMContactMethod::MultiVelocityBardenhagen);
        assert(cuda_solver.getContactMethod() == Blast::MPMContactMethod::MultiVelocityBardenhagen);

        cuda_solver.setImpactWelding(true);
        cuda_solver.setFrictionalHeating(true);
        cuda_solver.setThermalConduction(true);
        assert(cuda_solver.getEnableImpactWelding() == true);
        assert(cuda_solver.getEnableFrictionalHeating() == true);
        assert(cuda_solver.getEnableThermalConduction() == true);

        cuda_solver.setDemContact(true, 0.35f, 0.15f, 1.2f, Blast::MPMDEMContactMode::BallisticAndGas, 2.5f);
        assert(cuda_solver.getEnableDemContact() == true);
        assert(std::abs(cuda_solver.getDemFriction() - 0.35f) < 1e-6f);
        assert(std::abs(cuda_solver.getDemRestitution() - 0.15f) < 1e-6f);
        assert(std::abs(cuda_solver.getDemContactScale() - 1.2f) < 1e-6f);
        assert(cuda_solver.getDemContactMode() == Blast::MPMDEMContactMode::BallisticAndGas);
        assert(std::abs(cuda_solver.getDemVelocityThreshold() - 2.5f) < 1e-6f);
    }

    std::cout << "[PASS] test_ui_param_roundtrip: all JSON bool & MPM 3D setter/getter round-trips verified." << std::endl;
    return 0;
}
