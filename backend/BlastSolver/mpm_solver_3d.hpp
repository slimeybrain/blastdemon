#ifndef MPM_SOLVER_3D_HPP
#define MPM_SOLVER_3D_HPP

#include "mpm_solver_2d.hpp"
#include "constitutive_concrete_models.hpp"
#include "constitutive_crest_davis.hpp"
#include "constitutive_jwl.hpp"
#include "constitutive_lee_tarver.hpp"
#include "constitutive_mixture.hpp"
#include "VTKWriter.hpp"
#include "cfd_eos_water.hpp"
#include <vector>
#include <string>
#include <cmath>
#include <array>
#include <functional>

namespace Blast {

enum class MPMDEMContactMode : int {
    GasSolidOnly = 0,
    BallisticAndGas = 1,
    AllDynamic = 2
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HD_MPM_FUNC __host__ __device__
#else
#define HD_MPM_FUNC
#endif

enum class MPMContactMethod : int {
    SingleVelocity = 0,
    SubGridDEM = 1,
    MultiVelocityBardenhagen = 2
};

enum class MPMFormulation : int {
    UpdatedLagrangian = 0, // Standard ULMPM (default)
    TotalLagrangian = 1    // Reference-space TLMPM (zero tensile instability, crisp fracture)
};

struct MaterialTable3D {
    MPMMaterialModel material_model{MPMMaterialModel::Hypoelastic};

    // Three-Pillar Energetic Material Architecture
    SolidReactantEOS solid_model{SolidReactantEOS::MieGruneisen};
    ReactionKinetics burn_model{ReactionKinetics::ProgrammedBurn};
    DetonationProductEOS product_model{DetonationProductEOS::JWLProductGas};

    // Baseline Material Properties
    float density{7850.0f};               // kg/m^3
    float youngs_modulus{210.0e9f};        // Pa
    float poissons_ratio{0.3f};            // ratio
    float yield_stress{400.0e6f};          // Pa
    float hardening_modulus{1.0e9f};     // Pa
    float failure_strain{0.0f};          // strain (0.0 = non-fracturing unless > 0 or |jc_d1|>0 / |jc_d2|>0)
    float tensile_failure_stress{600.0e6f};// Pa

    // Concrete Standard Properties
    float fc{35.0e6f};                   // Unconfined compressive strength (Pa)
    float ft{3.5e6f};                    // Unconfined tensile strength (Pa)
    float G_f{150.0f};                   // Mode I tensile fracture energy (N/m = J/m^2)
    float moisture_content{0.0f};        // Pore water saturation ratio Sw in [0, 1]
    float dif_cap_compression{2.5f};     // Max compressive DIF rate enhancement cap
    float dif_cap_tension{8.0f};         // Max tensile DIF rate enhancement cap

    // RHT Concrete Model Parameters
    float rht_A{1.60f};                  // Failure surface parameter A
    float rht_N{0.61f};                  // Failure surface exponent N
    float rht_B{0.70f};                  // Residual surface parameter B
    float rht_M{0.80f};                  // Residual surface exponent M
    float rht_Q0{0.680f};                // Lode angle ratio parameter Q0
    float rht_BQ{0.0105f};               // Lode angle ratio slope BQ
    float rht_D1{0.04f};                 // Damage accumulation constant D1
    float rht_D2{1.0f};                  // Damage accumulation exponent D2
    float rht_p_crush{17.0e6f};          // Initial pore crush pressure (Pa)
    float rht_p_lock{600.0e6f};          // Fully locked solid compaction pressure (Pa)
    float rht_alpha0{1.22f};             // Initial porosity ratio alpha0 = rho_solid / rho_0
    float rht_n_comp{3.0f};              // Compaction exponent n
    float rht_betac{0.032f};             // Compressive strain rate exponent
    float rht_deltat{0.036f};            // Tensile strain rate exponent

    // K&C Concrete (MAT_072R3) Parameters
    bool kc_auto_generate{true};         // Auto-generate Malvar parameters from fc
    float kc_a0{11.6e6f};
    float kc_a1{0.45f};
    float kc_a2{4.28e-9f};
    float kc_a0y{5.2e6f};
    float kc_a1y{0.45f};
    float kc_a2y{4.28e-9f};
    float kc_a1r{0.75f};
    float kc_a2r{5.71e-9f};
    float kc_b1{1.60f};
    float kc_omega{0.50f};

    // CSCM (MAT_159) Concrete Parameters
    float cscm_alpha{14.0e6f};           // Shear surface intercept (Pa)
    float cscm_theta{0.15f};             // Shear surface linear slope
    float cscm_lambda{10.5e6f};          // Shear surface non-linear coefficient (Pa)
    float cscm_beta{2.85e-9f};           // Shear surface exponent (1/Pa)
    float cscm_R{5.0f};                  // Cap aspect ratio R
    float cscm_X0{87.5e6f};              // Initial cap position (Pa)
    float cscm_W{0.05f};                 // Max plastic volume strain W
    float cscm_D1{2.5e-9f};              // Cap hardening evolution parameter D1 (1/Pa)
    float cscm_D2{3.0e-17f};             // Cap hardening evolution parameter D2 (1/Pa^2)

    // Johnson-Cook Plasticity & Thermal Softening Parameters (zero-initialized unless JC model configured)
    float jc_A{0.0f};            // Initial yield stress (Pa)
    float jc_B{0.0f};            // Strain hardening constant (Pa)
    float jc_n{0.0f};            // Strain hardening exponent
    float jc_C{0.0f};            // Strain rate constant
    float jc_m{0.0f};            // Thermal softening exponent
    float jc_eps0_dot{1.0f};     // Reference strain rate (1/s)
    float T_melt{1793.0f};       // Melting temperature (K)
    float T_room{293.0f};        // Room reference temperature (K)
    float Cp{477.0f};            // Specific heat capacity (J/(kg K))

    // Mie-Grüneisen Shock EOS Parameters (zero-initialized unless explicitly configured)
    float mg_gamma0{0.0f};       // Grüneisen gamma parameter
    float mg_c0{0.0f};           // Bulk sound speed (m/s)
    float mg_s{0.0f};            // Hugoniot Us-Up slope

    // Davis Solid Reactant EOS Parameters
    float davis_c0{2050.0f};             // Bulk sound speed (m/s)
    float davis_s1{2.12f};               // Hugoniot Us-Up slope
    float davis_gamma0{0.65f};           // Grüneisen gamma
    float davis_cv{1000.0f};             // Specific heat capacity (J/(kg K))
    float davis_t0{293.0f};              // Reference room temperature (K)
    float davis_rho0{1895.0f};           // Unreacted solid reference density (kg/m^3)

    // Davis Product Gas EOS Parameters
    float davis_a{2.85f};                // High-density exponent parameter
    float davis_b{1.10f};                // Transition curvature exponent
    float davis_k{1.35f};                // Low-density adiabatic exponent
    float davis_vc{0.65f};               // Characteristic relative transition volume
    float davis_pc{12.5e9f};             // Characteristic transition pressure (Pa)
    float davis_q_det{3.90e6f};          // Specific heat of reaction / detonation energy (J/kg)

    // CREST Reaction Kinetics Rate Law Parameters
    float crest_b1{1.2e7f};              // Hot-spot ignition rate constant (1/s)
    float crest_c1{0.67f};               // Hot-spot unreacted power exponent
    float crest_m1{2.5f};                // Hot-spot entropy power exponent
    float crest_b2{3.5e6f};              // Main grain-growth rate constant (1/s)
    float crest_c2{0.50f};               // Growth reacted power exponent
    float crest_c3{0.67f};               // Growth unreacted power exponent
    float crest_m2{1.5f};                // Growth entropy power exponent
    float crest_s0{100.0f};              // Reference entropy scale (J/(kg K))
    float crest_s_threshold{45.0f};      // Shock entropy ignition threshold (J/(kg K))
    // --- AWE CREST (Handley 2006 / Cartwright 2016); active when crest_awe_c0 > 0 ---
    float crest_awe_K0s{14.24525e9f};    // Solid bulk modulus (Pa)
    float crest_awe_A1{2.417494f}, crest_awe_A2{2.208027f}, crest_awe_A3{0.0f};
    float crest_awe_B1{0.0f}, crest_awe_B2{0.0f}, crest_awe_B3{0.0f};
    float crest_awe_fc{0.0f}, crest_awe_delta{0.0f};
    float crest_awe_Gamma1{32.33557f}, crest_awe_Gamma2{3.596933f};
    float crest_awe_gamma00{0.4f}, crest_awe_m{2.0f};
    float crest_awe_c0{0.0f}, crest_awe_c1{2.0f}, crest_awe_c2{2.2e8f}, crest_awe_c3{2.5f};
    float crest_awe_c6{0.0f}, crest_awe_c8{1.6e-4f}, crest_awe_c9{1.0f};
    float crest_awe_c10{4.0e5f}, crest_awe_c11{1.8f}, crest_awe_c12{0.0f}, crest_awe_c13{0.0f};

    // JWL Product Gas EOS & Programmed Burn Parameters
    float jwl_A{373.77e9f};              // High pressure coefficient A (Pa)
    float jwl_B{3.747e9f};               // Moderate pressure coefficient B (Pa)
    float jwl_R1{4.15f};                 // High pressure exponent R1
    float jwl_R2{0.90f};                 // Moderate pressure exponent R2
    float jwl_omega{0.35f};              // Grüneisen ratio omega
    float det_vel{6930.0f};              // Detonation velocity D_cj (m/s)
    float detonation_energy{4.29e6f};    // Detonation chemical energy release e0 (J/kg)
    int   burn_zone_cells{4};            // Smeared burn zone cell width N_cells
    float cell_dx{0.0f};                 // Background grid cell size dx for smeared burn zone
    float tau_burn_min{1.0e-7f};         // Minimum burn duration limiter (s)

    // Lee-Tarver Ignition & Growth Parameters  (STRICT SI; default = LLNL PBX 9501, UCRL-JC-141967 Table 1,
    // converted with Blast::LeeTarver::fromLLNL_*; I[1/s], G1[1/(s Pa^y)], G2[1/(s Pa^z)])
    float lt_I{1.4e17f};                 // Ignition rate coefficient I (1/s)
    float lt_a{0.0f};                    // Ignition compression threshold a
    float lt_b{0.667f};                  // Ignition depletion exponent
    float lt_x{20.0f};                   // Ignition compression exponent
    float lt_G1{1.3e-14f};               // Growth rate coefficient G1 (1/(s Pa^y))
    float lt_c{0.667f};                  // Growth depletion exponent
    float lt_d{0.277f};                  // Growth reaction progress exponent
    float lt_y{2.0f};                    // Growth pressure exponent
    float lt_G2{4.0e-14f};               // Completion rate coefficient G2 (1/(s Pa^z))
    float lt_e{0.333f};                  // Completion depletion exponent
    float lt_g{1.0f};                    // Completion reaction progress exponent
    float lt_z{2.0f};                    // Completion pressure exponent
    float lt_ig_max{0.3f};               // Maximum ignition fraction F_ig_max
    float lt_growth_max{0.50f};          // Maximum growth fraction F_G1_max
    float lt_comp_min{0.50f};            // Minimum completion threshold F_G2_min

    // Unreacted-explosive JWL EOS (SolidReactantEOS::JWLReactant), strict SI.
    // p = A e^(-R1 V) + B e^(-R2 V) + omega Cv T / V ;  default = LLNL PBX 9501 unreacted JWL at T0 = 298 K
    float jwlr_A{7.32e14f};              // A (Pa)
    float jwlr_B{-5.2654e9f};            // B (Pa), calibrated so p(V=1, T0) = 0
    float jwlr_R1{14.1f};                // R1
    float jwlr_R2{1.41f};                // R2
    float jwlr_omega{0.8867f};           // Gruneisen omega
    float jwlr_Cv{2.7806e6f};            // Cv (Pa/K, per initial volume)
    float jwlr_T0{298.0f};               // Reference temperature (K)
    float jwlp_Cv{1.0e6f};               // Detonation-product heat capacity per INITIAL volume (Pa/K); LLNL 1.0e-5 Mbar/K = 1.0e6 Pa/K
    int   mixture_rule{1};               // 0 = linear blend, 1 = pressure equilibrium (volume additive)

    // Artificial Bulk Viscosity & Timestep Erosion Parameters
    float bulk_viscosity_b1{0.06f};       // Linear artificial bulk viscosity coefficient
    float bulk_viscosity_b2{1.20f};       // Quadratic artificial bulk viscosity coefficient
    float timestep_erosion_factor{0.10f}; // Timestep erosion ratio threshold

    // Material Removal & Erosion Criteria (Independent of constitutive failure)
    bool enable_strain_erosion{false};
    float erosion_strain{0.50f};          // Plastic strain erosion threshold (ep_bar >= erosion_strain)
    bool enable_stress_erosion{false};
    float erosion_stress{600.0e6f};       // Tensile hydrostatic stress threshold (Pa)
    bool enable_damage_erosion{false};
    bool enable_failed_cohesion{false};   // Crack-band residual cohesion of failed JC debris (default off)
    float failed_bulking_limit{1.5f};     // J at which failed-debris cohesion is fully released (>1)
    float max_damage{1.0f};               // Cumulative damage erosion threshold (damage >= max_damage)
    bool enable_timestep_erosion{false};
    float min_volume_ratio{0.02f};        // V / V0 minimum compression ratio limit
    float max_volume_ratio{5.00f};        // V / V0 maximum expansion ratio limit
    bool enable_density_erosion{false};   // Enable low-density particle erosion (e.g. expanded gas / cavitating fluid)
    float erosion_min_density{0.0f};      // Minimum physical density threshold rho_min (kg/m^3)
    float erosion_min_density_ratio{0.0f};// Minimum relative density ratio rho / rho0 in [0, 1]
    bool erode_to_fv_grid{true};          // When coupled to an FV grid, conservatively inject eroded fluid/gas into FV cells

    // Directional Crack Band & Non-Local Damage Regularization
    bool directional_crack_band{true};   // Bažant crack band angle normalization against mesh bias
    float nonlocal_radius{0.0f};          // Non-local damage interaction radius (m); 0.0 = mesh-dependent (1.5*dx when smoothing enabled)
    int smooth_plastic_strain{-1};        // -1 = inherit domain, 0 = Disabled, 1 = Enabled (per-material nonlocal smoothing)
    int enable_crack_splitting{-1};       // -1 = inherit domain, 0 = Disabled, 1 = Enabled (per-material DFGS crack splitting)
    int enable_gas_splitting{-1};         // -1 = inherit domain, 0 = Disabled, 1 = Enabled (per-material SPH particle splitting)
    int mpm_formulation{-1};              // -1 = inherit domain, 0 = ULMPM, 1 = TLMPM (per-material Total Lagrangian MPM)
    bool enable_cohesive_splitting{false};// Topological cohesive facet node-splitting per material
    float cohesive_fracture_energy{1000.0f}; // Mode-I/II cohesive fracture energy G_c (J/m^2)

    // Hyperelastic Material Parameters (Yeoh & Mooney-Rivlin)
    float yeoh_c10{0.57e6f};             // Pa
    float yeoh_c20{-0.047e6f};           // Pa
    float yeoh_c30{0.0033e6f};           // Pa
    float mr_c10{0.40e6f};               // Pa
    float mr_c01{0.10e6f};               // Pa
    float k_bulk{1.0e8f};                // Pa (Volumetric bulk modulus)

    // Concrete Damage Plasticity (CDP) Parameters
    float cdp_f_t0{3.5e6f};              // Uniaxial initial tensile yield (Pa)
    float cdp_f_c0{35.0e6f};             // Uniaxial initial compressive yield (Pa)
    float cdp_g_f{120.0f};               // Tensile fracture energy (N/m)
    float cdp_l_ch{0.05f};               // Characteristic crack band length (m)

    // Hill48 Orthotropic Plasticity Parameters
    float hill_F{0.35f};
    float hill_G{0.45f};
    float hill_H{0.55f};
    float hill_L{1.50f};
    float hill_M{1.50f};
    float hill_N{1.60f};
    float hill_sigma_y0{400.0e6f};       // Reference yield stress (Pa)

    // Per-Material Transfer Scheme Override
    int transfer_scheme{-1};             // -1 = Inherit domain default, otherwise MPMTransferScheme

    // Realistic Fragmentation & DEM Transition Physics Parameters
    bool enable_heterogeneity{false};     // Enable spatial Weibull flaw scatter (false = homogeneous)
    float weibull_modulus{0.0f};          // Weibull flaw distribution shape parameter m (0.0 = homogeneous/disabled)
    float weibull_scale{1.0f};            // Weibull flaw distribution scale factor
    float weibull_ref_volume{0.0f};       // Reference flaw volume V_ref (m^3): <= 0.0 = scale-free RVE scatter; > 0.0 = Griffith size scaling
    float weibull_corr_length{0.0f};      // Physical microstructural correlation length l_corr (m); <= 0.0 = auto material-class default
    uint32_t weibull_seed{42u};           // Deterministic PRNG realization seed
    float weibull_origin[3]{0.0f, 0.0f, 0.0f}; // Object-local centroid origin for translation-invariant spatial sampling

    // Directional Material Anisotropy & Orientation
    bool enable_anisotropy{false};        // Enable directional material anisotropy (false = isotropic)
    float anisotropy_ratio{1.0f};         // Transverse-to-longitudinal yield strength ratio (0.5 to 2.0, 1.0 = isotropic)
    float anisotropy_dir[3]{1.0f, 0.0f, 0.0f}; // Primary material orientation / rolling / fiber axis vector
    float jc_d1{0.0f};                   // Johnson-Cook damage parameter D1 (when |D1|>0 or |D2|>0, authoritative D1+D2*exp(D3*sigma*) locus; when D1=D2=0, failure_strain fallback applies)
    float jc_d2{0.0f};                   // Johnson-Cook damage parameter D2
    float jc_d3{0.0f};                   // Johnson-Cook damage parameter D3
    float jc_d4{0.0f};                   // Johnson-Cook damage parameter D4
    float jc_d5{0.0f};                   // Johnson-Cook damage parameter D5

    // Tait Water / Fluid Parameters
    float tait_gamma{7.15f};             // Tait adiabatic exponent
    float tait_B{3.039e8f};              // Tait bulk constant (Pa)
    float tait_rho0{1000.0f};            // Reference density (kg/m^3)
    float tait_c0{1482.0f};              // Reference sound speed (m/s)
    float tait_p_cav{0.0f};              // Cavitation pressure limit (Pa)
    float tait_p0{0.0f};                 // Ambient reference pressure (Pa, 0.0 for gauge, 101325.0 for absolute)
    float tait_viscosity{1.002e-3f};     // Dynamic shear viscosity (Pa s)
    int   tait_variant{0};               // 0 = Isentropic, 1 = Caloric Gruneisen, 2 = Shock Hugoniot
    float tait_gruneisen{0.28f};         // Gruneisen parameter Gamma
    float ideal_gamma{1.4f};             // Ideal gas adiabatic exponent gamma = cp/cv
    float ideal_R{287.058f};             // Specific gas constant R (J/(kg*K))

    // Drucker-Prager, Mohr-Coulomb & Geological Cap Geomaterial Parameters
    float dp_cohesion{20.0e3f};          // Cohesion c (Pa)
    float dp_friction_angle{30.0f};      // Friction angle phi (degrees)
    float dp_dilatancy_angle{0.0f};      // Dilatancy angle psi (degrees)
    float dp_tensile_cutoff{10.0e3f};    // Tensile stress cutoff (Pa)
    float dp_hardening_modulus{0.0f};    // Plastic hardening modulus H (Pa)

    // Cowper-Symonds Viscoplastic Strain-Rate Scaling (Hypoelastic / *MAT_024)
    float cs_C{0.0f};                    // Strain rate parameter C (1/s; <= 0 disables rate scaling)
    float cs_P{0.0f};                    // Strain rate exponent P (dim; <= 0 disables rate scaling)

    // Geological Elliptical Pore-Crush Cap (*MAT_025 / Soils & Porous Rock)
    float cap_X0{0.0f};                  // Initial hydrostatic crush intercept X0 (Pa)
    float cap_W{0.0f};                   // Maximum plastic volumetric compaction porosity W (dim)
    float cap_D1{0.0f};                  // Cap hardening compressibility D1 (1/Pa)
    float cap_D2{0.0f};                  // Secondary quadratic cap compressibility D2 (1/Pa^2)
    float cap_R{2.0f};                   // Cap ellipse aspect ratio R (semi-major / semi-minor)

    // Johnson-Holmquist JH-2 Brittle Ceramics & Glass (*MAT_110)
    float jh2_sigma_hel{0.0f};           // Equivalent strength at HEL sigma_HEL (Pa)
    float jh2_p_hel{0.0f};               // Hydrostatic pressure at HEL P_HEL (Pa)
    float jh2_t_max{0.0f};               // Maximum tensile hydrostatic strength T (Pa)
    float jh2_A{0.0f};                   // Intact strength coefficient A
    float jh2_N{0.6f};                   // Intact strength pressure exponent N
    float jh2_B{0.0f};                   // Fractured strength coefficient B
    float jh2_M{0.6f};                   // Fractured strength pressure exponent M
    float jh2_C{0.0f};                   // Strain rate sensitivity C
    float jh2_D1{0.0f};                  // Fracture strain coefficient D1
    float jh2_D2{1.0f};                  // Fracture strain exponent D2
    float jh2_K1{0.0f};                  // Polynomial EOS bulk modulus K1 (Pa)
    float jh2_K2{0.0f};                  // Polynomial EOS quadratic constant K2 (Pa)
    float jh2_K3{0.0f};                  // Polynomial EOS cubic constant K3 (Pa)
    float jh2_beta{1.0f};                // Elastic shear energy to bulking pressure fraction [0, 1]

    // Hoek-Brown Generalized Rock Mass (*MAT_HOEK_BROWN)
    float hb_sigma_ci{0.0f};             // Intact rock uniaxial compressive strength sigma_ci (Pa)
    float hb_mi{10.0f};                  // Intact rock petrographic constant m_i (dim)
    float hb_gsi{100.0f};                // Geological Strength Index GSI in [0, 100] (100 = intact)
    float hb_D{0.0f};                    // Blast / excavation disturbance factor D in [0, 1]

    // Deshpande-Fleck Crushable Foam (*MAT_063 / Cellular Attenuators)
    float foam_plateau_stress{0.0f};       // Plateau crushing stress sigma_p (Pa)
    float foam_densification_strain{0.5f}; // Lock-up volumetric strain eps_lock (dim)
    float foam_alpha{1.5f};                // Yield ellipse shape parameter alpha_foam (dim)
    float foam_hardening{0.0f};            // Linear plateau tangent modulus H_foam (Pa)

    // Steinberg-Guinan High-Pressure Shock Metal (*MAT_011)
    float sg_Y0{0.0f};                   // Initial yield stress Y0 (Pa)
    float sg_Ymax{0.0f};                 // Saturated work-hardened yield ceiling Y_max (Pa)
    float sg_beta{0.0f};                 // Work-hardening coefficient beta (dim)
    float sg_n{0.0f};                    // Work-hardening exponent n (dim)
    float sg_bp{0.0f};                   // Pressure derivative b' = (dG/dP)/G0 = (dY/dP)/Y0 (1/Pa)
    float sg_bT{0.0f};                   // Thermal softening magnitude h = -(dG/dT)/G0 > 0 (1/K)

    // RHT Elastic Shear Strength Ratio
    float rht_f_el_c{0.53f};             // Elastic compressive strength ratio f_e = Y_elastic / fc

    HD_MPM_FUNC void synchronizePillars() {
        if (material_model == MPMMaterialModel::CRESTReactiveBurn) {
            if (burn_model == ReactionKinetics::ProgrammedBurn) burn_model = ReactionKinetics::CRESTEntropy;
            if (solid_model == SolidReactantEOS::MieGruneisen) solid_model = SolidReactantEOS::DavisSolid;
            if (product_model == DetonationProductEOS::JWLProductGas) product_model = DetonationProductEOS::DavisProduct;
        } else if (material_model == MPMMaterialModel::LeeTarverIgnitionGrowth) {
            if (burn_model == ReactionKinetics::ProgrammedBurn) burn_model = ReactionKinetics::LeeTarverODE;
            if (solid_model == SolidReactantEOS::DavisSolid) solid_model = SolidReactantEOS::JWLReactant;
            if (product_model == DetonationProductEOS::DavisProduct) product_model = DetonationProductEOS::JWLProductGas;
        } else if (material_model == MPMMaterialModel::JWLProgrammedBurn) {
            if (solid_model == SolidReactantEOS::DavisSolid) solid_model = SolidReactantEOS::MieGruneisen;
            if (product_model == DetonationProductEOS::DavisProduct) product_model = DetonationProductEOS::JWLProductGas;
        }
    }
};

// Cauchy stress tensor stored compactly in symmetric Voigt format:
// data[0]=xx, data[1]=yy, data[2]=zz, data[3]=xy, data[4]=yz, data[5]=zx
struct SymmetricTensor3D {
    float data[6]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    HD_MPM_FUNC SymmetricTensor3D() = default;
    HD_MPM_FUNC SymmetricTensor3D(float xx, float yy, float zz, float xy, float yz, float zx)
        : data{xx, yy, zz, xy, yz, zx} {}
    HD_MPM_FUNC SymmetricTensor3D(const float s[3][3]) {
        data[0] = s[0][0]; data[1] = s[1][1]; data[2] = s[2][2];
        data[3] = s[0][1]; data[4] = s[1][2]; data[5] = s[2][0];
    }

    HD_MPM_FUNC inline void zero() {
        data[0] = data[1] = data[2] = data[3] = data[4] = data[5] = 0.0f;
    }

    HD_MPM_FUNC inline SymmetricTensor3D& operator=(const float s[3][3]) {
        data[0] = s[0][0]; data[1] = s[1][1]; data[2] = s[2][2];
        data[3] = s[0][1]; data[4] = s[1][2]; data[5] = s[2][0];
        return *this;
    }

    HD_MPM_FUNC inline void set(float xx, float yy, float zz, float xy, float yz, float zx) {
        data[0] = xx; data[1] = yy; data[2] = zz;
        data[3] = xy; data[4] = yz; data[5] = zx;
    }

    HD_MPM_FUNC inline void setIsotropic(float p_hydro) {
        data[0] = -p_hydro; data[1] = -p_hydro; data[2] = -p_hydro;
        data[3] = 0.0f; data[4] = 0.0f; data[5] = 0.0f;
    }

    HD_MPM_FUNC inline SymmetricTensor3D& operator*=(float s) {
        data[0] *= s; data[1] *= s; data[2] *= s;
        data[3] *= s; data[4] *= s; data[5] *= s;
        return *this;
    }

    struct RowProxy {
        float* ptr;
        int r;
        HD_MPM_FUNC inline float& operator[](int c) {
            if (r == c) return ptr[r];
            if ((r == 0 && c == 1) || (r == 1 && c == 0)) return ptr[3];
            if ((r == 1 && c == 2) || (r == 2 && c == 1)) return ptr[4];
            return ptr[5];
        }
        HD_MPM_FUNC inline float operator[](int c) const {
            if (r == c) return ptr[r];
            if ((r == 0 && c == 1) || (r == 1 && c == 0)) return ptr[3];
            if ((r == 1 && c == 2) || (r == 2 && c == 1)) return ptr[4];
            return ptr[5];
        }
    };

    struct ConstRowProxy {
        const float* ptr;
        int r;
        HD_MPM_FUNC inline float operator[](int c) const {
            if (r == c) return ptr[r];
            if ((r == 0 && c == 1) || (r == 1 && c == 0)) return ptr[3];
            if ((r == 1 && c == 2) || (r == 2 && c == 1)) return ptr[4];
            return ptr[5];
        }
    };

    HD_MPM_FUNC inline RowProxy operator[](int r) { return RowProxy{data, r}; }
    HD_MPM_FUNC inline ConstRowProxy operator[](int r) const { return ConstRowProxy{data, r}; }
};

// Exact 2nd-order orthogonal Cayley stress rotation:
//   R = (I + 0.5*dW)*(I - 0.5*dW)^(-1) = I + (1 / (1 + 0.25*theta^2)) * (dW + 0.5*dW^2)
//   sigma_out = R * sigma_in * R^T
// Strictly orthogonal (R*R^T = I, det(R) = 1) for all spin rates |w|*dt with zero trig/sqrt calls,
// preserving principal stresses and J2 invariants without 1st-order Jaumann O((|w|*dt)^2) inflation.
HD_MPM_FUNC inline void rotate_stress_cayley_3d(const float sigma_in[3][3], const float W[3][3], float dt, float sigma_out[3][3]) {
    const float w01 = W[0][1] * dt;
    const float w02 = W[0][2] * dt;
    const float w12 = W[1][2] * dt;
    const float theta2 = w01 * w01 + w02 * w02 + w12 * w12;
    const float c = 1.0f / (1.0f + 0.25f * theta2);
    const float h_c = 0.5f * c;

    const float dW[3][3] = {
        { 0.0f,  w01,  w02},
        {-w01,  0.0f,  w12},
        {-w02, -w12,  0.0f}
    };

    float R[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float dW2_ij = dW[i][0] * dW[0][j] + dW[i][1] * dW[1][j] + dW[i][2] * dW[2][j];
            R[i][j] = (i == j ? 1.0f : 0.0f) + c * dW[i][j] + h_c * dW2_ij;
        }
    }

    float tmp[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            tmp[i][j] = R[i][0] * sigma_in[0][j] + R[i][1] * sigma_in[1][j] + R[i][2] * sigma_in[2][j];
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            sigma_out[i][j] = tmp[i][0] * R[j][0] + tmp[i][1] * R[j][1] + tmp[i][2] * R[j][2];
        }
    }
}

HD_MPM_FUNC inline void rotate_stress_cayley_3d(const SymmetricTensor3D& sigma_in, const float W[3][3], float dt, float sigma_out[3][3]) {
    const float s_mat[3][3] = {
        {sigma_in.data[0], sigma_in.data[3], sigma_in.data[5]},
        {sigma_in.data[3], sigma_in.data[1], sigma_in.data[4]},
        {sigma_in.data[5], sigma_in.data[4], sigma_in.data[2]}
    };
    rotate_stress_cayley_3d(s_mat, W, dt, sigma_out);
}

struct MPMParticle3D {
    // Kinematics & Position in 3D
    float x[3];         // Position (x, y, z)
    float v[3];         // Velocity (vx, vy, vz)
    float B[3][3];      // APIC affine velocity matrix (3x3)
    float L_grad[3][3]; // True continuum velocity gradient from shape function derivatives (3x3)
    float lp[3];        // GIMP particle domain half-widths (lx, ly, lz)

    // Mass & Volume
    float m;            // Mass
    float V0;           // Initial volume
    float V;            // Current volume
    float rho{0.0f};    // Current density
    float J{1.0f};      // Relative volume deformation ratio (V / V0)

    // Dynamic State Variables
    float e_int{0.0f};           // Specific internal energy (J/kg)
    float temperature{293.0f};   // Current temperature (K)
    SymmetricTensor3D sigma;     // Cauchy stress tensor (compact 6-float Voigt: xx, yy, zz, xy, yz, zx)
    float ep_bar{0.0f};          // Equivalent plastic strain
    float ep_nl_prev{0.0f};      // Previous integral-nonlocal equivalent plastic strain (Pijaudier-Cabot & Bazant)
    float damage{0.0f};          // Scalar damage D in [0, 1]
    float lambda{0.0f};          // Modified damage scaling parameter (K&C / CSCM cap) / Reaction progress [0, 1]
    float t_arrival{1.0e10f};    // Programmed detonation arrival time (s)
    float v_min{1.0f};           // Minimum relative volume reached (V_min / V0)
    float s_shock{0.0f};         // Latched peak shock entropy (J/(kg K))
    bool has_failed{false};      // Total failure status flag
    uint8_t state{0};            // 0 = INTACT_MPM, 1 = DISCRETE_DEM
    float contact_radius{0.005f};// Assigned DEM contact and aerodynamic projected radius (m)
    int cluster_id{0};           // Macro-fragment grouping cluster ID
    float weibull_factor{1.0f};  // Persistent intrinsic microstructural flaw factor
    int object_id{0};            // Object / Material Table ID
    int material_id{0};          // Material Multi-Velocity Field ID
    int transfer_scheme{-1};     // -1 = Inherit domain default, otherwise MPMTransferScheme
    int aux_state_idx{-1};       // Lazy index into MPMSolver3D::m_aux_states (hyperelastic F / Hill48 triad)
};

struct MPMParticleAux3D {
    float F[3][3]{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    float hill_a1[3]{1.0f, 0.0f, 0.0f};
    float hill_a2[3]{0.0f, 1.0f, 0.0f};
};

struct alignas(32) MPMGridNode3D {
    float m{0.0f};            // Total Mass (4B)
    float p[3]{0.0f, 0.0f, 0.0f};         // Total Momentum (px, py, pz) (12B)
    float f_ext[3]{0.0f, 0.0f, 0.0f};     // External force (FSI coupling) (12B)
    float f_int[3]{0.0f, 0.0f, 0.0f};     // Internal stress force (12B)
    float plastic_strain{0.0f}; // Interpolated plastic strain for smoothing (4B)
    float pressure{0.0f};       // Mass-weighted continuum pressure (Pa) for zonal coupling and telemetry (4B)
    float m_solid{0.0f};        // Solid mass excluding fluid TaitWater (4B)
    float v_solid{0.0f};        // Condensed-phase intact solid & unreacted HE volume (sum N_i V_p) (4B)
    float m_energetic{0.0f};    // Energetic gaseous explosive mass (4B)
    float m_reacted{0.0f};      // Reacted JWL explosive mass (4B)
    float v_energetic{0.0f};    // Shape-weighted volume of energetic particles (sum N_i V_p) (4B)
    float v_reacted{0.0f};      // Shape-weighted volume of reacted products (sum N_i V_p lambda) (4B)
    float temperature{293.0f};  // Mass-weighted nodal temperature (K) (4B)
    float dT_cond{0.0f};        // Grid thermal conduction increment (K) (4B)
    float t_star{0.0f};         // Mass-weighted homologous temperature T* in [0, 1] (4B)
    float q_fric{0.0f};         // Contact frictional heating specific energy increment (J/kg) (4B)
    float w_sum{0.0f};          // Dimensionless nodal shape-function support completeness sum_p N_I(x_p) (4B)
    float ke_p2g_raw{0.0f};     // APIC incoming scatter KE -> P2G projection dissipation J/kg (fits inside 96B alignas(32) padding)

    static constexpr float MIN_MASS = 1.0e-20f;
    float v(int i) const { return m > MIN_MASS ? p[i] / m : 0.0f; }
};

// Damage-Field Gradient Splitting (DFGS, Homel & Herbold 2017) per-node state.
// Allocated ONLY when enable_crack_splitting == true (0 bytes overhead when disabled).
struct alignas(16) DFGSNode3D {
    float d_weighted{0.0f};            // Pass 1: sum_p N_Ip m_p D_p -> normalized nodal damage D_I
    float d_w{0.0f};                   // Pass 1: sum_p N_Ip m_p D_p^2 (crack ridge centroid weight)
    float d_max{0.0f};                 // Pass 1: max_p D_p touching node I
    float alpha_sep{0.0f};             // Pass 2: crack separation factor in [0, 1]; 0 = unsplit
    float x_d[3]{0.0f, 0.0f, 0.0f};    // Crack ridge centroid x_D_I in domain-local coords
    float g[3]{0.0f, 0.0f, 0.0f};      // 26-point isotropic damage gradient grad(D_I)
    float n[3]{0.0f, 0.0f, 0.0f};      // Unit crack plane normal from 3x3 structure tensor S_I
    float m_side[2]{0.0f, 0.0f};       // Split nodal masses (side 0 = +, side 1 = -)
    float p_side[2][3]{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    float f_side[2][3]{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    float v_side[2][3]{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    float dv_side[2][3]{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    int split_mat_id{-1};              // Material/velocity field index owning the split on multi-material nodes
};

// Total Lagrangian MPM (TLMPM, de Vaucorbeil et al. 2020) per-object reference grid metadata.
// Allocated ONLY when at least one solid material uses TLMPM (0 bytes overhead for ULMPM).
struct alignas(16) TLMPMBodyInfo3D {
    int obj_id{-1};
    int nx{0}, ny{0}, nz{0};
    float ox{0.0f}, oy{0.0f}, oz{0.0f};
    int node_offset{0};  // Offset into flat TLMPMRefNode3D pool
    int num_nodes{0};    // nx * ny * nz
    int is_tl{0};        // 1 = active TLMPM solid body, 0 = ULMPM
    int _pad{0};
};

// Reference-space grid node for TLMPM (fixed at t = 0, zero cell-crossing or tensile instability).
struct alignas(32) TLMPMRefNode3D {
    float m0{0.0f};                    // Active reference nodal mass
    float p[3]{0.0f, 0.0f, 0.0f};      // Momentum
    float f_int[3]{0.0f, 0.0f, 0.0f};  // Internal force: -sum_p V0_p * P_p * grad_0 N_I(X_p)
    float f_ext[3]{0.0f, 0.0f, 0.0f};  // External force (gravity + spatial contact/FSI impulse)
    float v[3]{0.0f, 0.0f, 0.0f};      // Old velocity p / m0
    float v_new[3]{0.0f, 0.0f, 0.0f};  // Updated velocity v + dt * (reg * f_int + f_ext) / m0
    float a_int[3]{0.0f, 0.0f, 0.0f};  // Pure internal acceleration (reg * f_int) / m0
    float w_sum{0.0f};                 // Reference nodal support completeness sum_p N_I(X_p)
    float _pad{0.0f};
};

// Reference-space DFGS crack-splitting node for TLMPM (lazy-allocated ONLY when TLMPM + DFGS are both active).
struct alignas(32) TLMPMDFGSNode3D {
    float m_dmg_denom{0.0f};        // Total reference mass (intact + failed) for D_I normalization
    float d_weighted{0.0f};         // sum w * m * D
    float d_w{0.0f};                // sum w * m * D^2
    float d_max{0.0f};              // max D touching this reference node
    float x_d[3]{0.0f, 0.0f, 0.0f}; // Weighted crack ridge centroid in reference space X0
    float g[3]{0.0f, 0.0f, 0.0f};   // Reference-space Sobel damage gradient grad_0 D_I
    float n[3]{0.0f, 0.0f, 0.0f};   // Dominant crack normal in reference space X0
    float alpha_sep{0.0f};          // Separation ramp [0, 1] for D_max in [0.70, 0.99]
    float m_side[2]{0.0f, 0.0f};
    float w_sum_side[2]{0.0f, 0.0f};
    float p_side[2][3]{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    float f_int_side[2][3]{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    float f_ext_side[2][3]{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    float v_side[2][3]{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    float v_new_side[2][3]{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
};

// Per-particle TLMPM state (lazy-allocated ONLY when TLMPM is active; 0 bytes for ULMPM).
struct alignas(16) TLMPMParticleState3D {
    float X0[3]{0.0f, 0.0f, 0.0f};         // Reference position at t = 0
    float lp0[3]{0.0f, 0.0f, 0.0f};        // Initial particle half-lengths at t = 0 (for GIMP)
    float F[9]{1,0,0, 0,1,0, 0,0,1};       // Total 3x3 deformation gradient F_p (row-major)
    float B_ref[9]{0,0,0, 0,0,0, 0,0,0};   // Reference-space APIC affine matrix C_ref = dv/dX (row-major)
    float f_int_p[3]{0.0f, 0.0f, 0.0f};    // Gathered internal force m_p * sum_I w_I * a_int_I
    float dv_contact[3]{0.0f, 0.0f, 0.0f}; // Contact/FSI velocity impulse mapped from spatial grid
    float grad_dv_contact[9]{0,0,0, 0,0,0, 0,0,0}; // Spatial gradient grad_x(dv_contact) (row-major 3x3)
    float ep_nl{0.0f};                     // Smoothed nonlocal plastic strain gathered from spatial grid
    float q_fric{0.0f};                    // Frictional heating increment gathered from spatial grid (J/kg)
    float dT_cond{0.0f};                   // Grid thermal conduction increment gathered from spatial grid (K)
    int body_idx{-1};                      // Index into TLMPMBodyInfo3D array (-1 if ULMPM)
    int tl_active{0};                      // 1 = active TLMPM, 0 = ULMPM or handed-off failed/inverted
    float _pad{0.0f};
};

enum class MPMBoundaryCondition3D {
    Sticky = 0,        // No-slip (v = 0)
    FreeSlip = 1,      // Normal velocity v_n = 0, tangential free
    Reflecting = 2,    // Symmetric velocity reflection
    Terminate = 3,     // Terminate simulation when particles cross boundary
    LysmerDashpot = 4, // Lysmer-Kuhlemeyer viscous absorbing boundary
    Transmitting = 5   // Free outflow: particles pass out of domain and stop being processed
};

struct LysmerDashpotParams {
    float rho{2000.0f};           // Soil/rock bulk density (kg/m^3)
    float c_p{2000.0f};           // Compressional / P-wave velocity (m/s)
    float c_s{1000.0f};           // Shear / S-wave velocity (m/s)
    float normal_relaxation{1.0f}; // Dimensionless dashpot efficiency factor
    float shear_relaxation{1.0f};
};

struct MPMDetonator3D {
    float x{0.5f};
    float y{0.5f};
    float z{0.5f};
    float radius{0.01f};
    float time_delay{0.0f};
    bool track_mpm_velocity{false};
    bool fired{false};
    int target_object_id{-1};
};

// Zero-overhead 3D Grid Accessor Abstraction supporting both Dense Flat and 8x8x8 Block-Sparse Tile Pools.
// In Dense mode (tile_table == nullptr && tile_hash_mask == 0), slotIndex(i, j, k) compiles to (i * ny + j) * nz + k.
// In Sparse mode, slotIndex(i, j, k) resolves 8x8x8 tile slot in O(1) via direct table (small grids) or 64-bit hash table (large >4B-cell grids).
struct MPMGridView3D {
    int nx{0};
    int ny{0};
    int nz{0};
    int ntx{0};
    int nty{0};
    int ntz{0};
    const int* tile_table{nullptr};
    const uint64_t* tile_hash_keys{nullptr};
    const int* tile_hash_vals{nullptr};
    uint32_t tile_hash_mask{0};
    const int* dfgs_tile_map{nullptr}; // Maps sparse tile_id -> compact DFGS tile_id (-1 = non-DFGS tile)

    static constexpr int TILE_SHIFT      = 2;  // 2^2 = 4
    static constexpr int TILE_DIM        = 4;  // 4x4x4 = 64 nodes per tile
    static constexpr int TILE_MASK       = 3;
    static constexpr int TILE_NODES      = 64;
    static constexpr int TILE_NODE_SHIFT = 6;  // 3 * TILE_SHIFT = 6 (2^6 = 64)
    static constexpr int TILE_NODE_MASK  = 63; // TILE_NODES - 1
    static constexpr size_t DIRECT_TILE_LIMIT = 4194304ULL; // 16 MB max direct tile directory; larger domains use hash table
    static constexpr uint64_t EMPTY_TILE_KEY = 0xFFFFFFFFFFFFFFFFULL;

    HD_MPM_FUNC static inline long long packTileSlot(int t_slot, int lx, int ly, int lz) {
        return (static_cast<long long>(t_slot) << TILE_NODE_SHIFT) |
               (static_cast<long long>(lx) << (2 * TILE_SHIFT)) |
               (static_cast<long long>(ly) << TILE_SHIFT) |
               static_cast<long long>(lz);
    }

    HD_MPM_FUNC inline long long dfgsSlotFromGridSlot(long long grid_slot) const {
        if (grid_slot < 0) return -1;
        if (!dfgs_tile_map) return grid_slot;
        const int tile_id = static_cast<int>(grid_slot >> TILE_NODE_SHIFT);
        const int dfgs_tile = dfgs_tile_map[tile_id];
        if (dfgs_tile < 0) return -1;
        return (static_cast<long long>(dfgs_tile) << TILE_NODE_SHIFT) | (grid_slot & static_cast<long long>(TILE_NODE_MASK));
    }

    HD_MPM_FUNC static inline uint64_t packTileKey(int tx, int ty, int tz) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(tx) & 0x1FFFFFu) << 42) |
               (static_cast<uint64_t>(static_cast<uint32_t>(ty) & 0x1FFFFFu) << 21) |
               (static_cast<uint64_t>(static_cast<uint32_t>(tz) & 0x1FFFFFu));
    }

    HD_MPM_FUNC static inline uint32_t hashTileKey(uint64_t k) {
        k ^= k >> 30;
        k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 27;
        k *= 0x94d049bb133111ebULL;
        k ^= k >> 31;
        return static_cast<uint32_t>(k);
    }

    HD_MPM_FUNC inline bool isValidCoords(int i, int j, int k) const {
        return i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz;
    }

    HD_MPM_FUNC inline long long slotIndex(int i, int j, int k) const {
        if (!isValidCoords(i, j, k)) return -1;
        if (tile_hash_mask != 0u && tile_hash_keys != nullptr && tile_hash_vals != nullptr) {
            const int tx = i >> TILE_SHIFT;
            const int ty = j >> TILE_SHIFT;
            const int tz = k >> TILE_SHIFT;
            const uint64_t key = packTileKey(tx, ty, tz);
            uint32_t h = hashTileKey(key) & tile_hash_mask;
            int t_slot = -1;
            for (uint32_t probe = 0; probe <= tile_hash_mask; ++probe) {
                const uint64_t k_cur = tile_hash_keys[h];
                if (k_cur == key) { t_slot = tile_hash_vals[h]; break; }
                if (k_cur == EMPTY_TILE_KEY) break;
                h = (h + 1u) & tile_hash_mask;
            }
            if (t_slot < 0) return -1;
            return packTileSlot(t_slot, i & TILE_MASK, j & TILE_MASK, k & TILE_MASK);
        }
        if (tile_table == nullptr) {
            return (static_cast<long long>(i) * ny + j) * nz + k;
        }
        const int tx = i >> TILE_SHIFT;
        const int ty = j >> TILE_SHIFT;
        const int tz = k >> TILE_SHIFT;
        const int t_slot = tile_table[(static_cast<size_t>(tx) * static_cast<size_t>(nty) + static_cast<size_t>(ty)) * static_cast<size_t>(ntz) + static_cast<size_t>(tz)];
        if (t_slot < 0) return -1;
        return packTileSlot(t_slot, i & TILE_MASK, j & TILE_MASK, k & TILE_MASK);
    }

    HD_MPM_FUNC inline long long slotIndexFromLogical(size_t logical_idx) const {
        if (tile_table == nullptr && tile_hash_mask == 0u) return static_cast<long long>(logical_idx);
        if (ny <= 0 || nz <= 0) return -1;
        const int k = static_cast<int>(logical_idx % static_cast<size_t>(nz));
        const size_t ij = logical_idx / static_cast<size_t>(nz);
        const int j = static_cast<int>(ij % static_cast<size_t>(ny));
        const int i = static_cast<int>(ij / static_cast<size_t>(ny));
        return slotIndex(i, j, k);
    }
};

class MPMSolver3D {
public:
    MPMSolver3D();
    ~MPMSolver3D() = default;

    // Detonator & Point Initiation Management
    void clearDetonators() { m_detonators.clear(); }
    void addDetonator(float x, float y, float z, float radius, float time_delay, bool track_velocity, int target_object_id = -1);
    void addDetonator(const MPMDetonator3D& det) { m_detonators.push_back(det); }
    const std::vector<MPMDetonator3D>& getDetonators() const { return m_detonators; }
    std::vector<MPMDetonator3D>& getDetonators() { return m_detonators; }
    bool interpolateGridVelocity(float x, float y, float z, float& vx, float& vy, float& vz, int target_object_id = -1) const;
    void updateDetonators(float dt);
    void fireDetonator(MPMDetonator3D& det);

    // Initialization & Grid Setup
    void initializeGrid(int nx, int ny, int nz, float dx, float dy, float dz, float xmin = 0.0f, float ymin = 0.0f, float zmin = 0.0f);
    void setDomainGeometry(float dx, float dy, float dz, float xmin = 0.0f, float ymin = 0.0f, float zmin = 0.0f, int nx = 32, int ny = 32, int nz = 32);
    void setSparseGridMode(bool enable);
    bool isSparseGridMode() const { return m_sparse_grid_mode; }
    MPMGridView3D getGridView() const {
        return MPMGridView3D{m_nx, m_ny, m_nz, m_ntx, m_nty, m_ntz,
                             (m_sparse_grid_mode && !m_tile_table.empty()) ? m_tile_table.data() : nullptr,
                             (m_sparse_grid_mode && m_tile_hash_mask != 0u && !m_tile_hash_keys.empty()) ? m_tile_hash_keys.data() : nullptr,
                             (m_sparse_grid_mode && m_tile_hash_mask != 0u && !m_tile_hash_vals.empty()) ? m_tile_hash_vals.data() : nullptr,
                             m_sparse_grid_mode ? m_tile_hash_mask : 0u};
    }
    MPMGridView3D getHostGridView() const { return getGridView(); }
    size_t getNumActiveTiles() const { return m_active_tiles.size(); }
    size_t getTileCapacity() const { return m_tile_capacity; }
    size_t getTotalLogicalTiles() const { return static_cast<size_t>(m_ntx) * m_nty * m_ntz; }
    int getSparseActiveTileCount() const { return static_cast<int>(getNumActiveTiles()); }
    int getSparseMaxActiveTiles() const { return static_cast<int>(getTileCapacity()); }
    void setTransferScheme(MPMTransferScheme scheme) { m_transfer_scheme = scheme; }
    void setVelocityScheme(MPMVelocityScheme scheme) { m_velocity_scheme = scheme; }
    void setTimeScheme(MPMTimeIntegrationScheme scheme) { m_time_scheme = scheme; }
    void setSmoothPlasticStrain(bool smooth) { m_smooth_plastic_strain = smooth; }
    bool getSmoothPlasticStrain() const { return m_smooth_plastic_strain; }
    void setNonlocalRadius(float r) { m_nonlocal_radius = (r > 0.0f) ? r : 0.0f; }
    float getNonlocalRadius() const { return m_nonlocal_radius; }
    void setFlipBlend(float alpha) { m_flip_blend = alpha; }
    float getFlipBlend() const { return m_flip_blend; }
    float getXMin() const { return m_xmin; }
    float getYMin() const { return m_ymin; }
    float getZMin() const { return m_zmin; }
    void setBoundaryConditions(MPMBoundaryCondition3D x_min, MPMBoundaryCondition3D x_max,
                               MPMBoundaryCondition3D y_min, MPMBoundaryCondition3D y_max,
                               MPMBoundaryCondition3D z_min, MPMBoundaryCondition3D z_max);
    bool is_terminated() const { return m_terminated; }
    void resetTermination() { m_terminated = false; }
    void setLysmerParams(const LysmerDashpotParams& params) { m_lysmer_params = params; }
    const LysmerDashpotParams& getLysmerParams() const { return m_lysmer_params; }

    // Gravity & Stratified Initial Condition
    void setGravity(float gx, float gy, float gz) {
        m_gravity[0] = gx;
        m_gravity[1] = gy;
        m_gravity[2] = gz;
        m_has_gravity = (gx != 0.0f || gy != 0.0f || gz != 0.0f);
    }
    bool hasGravity() const { return m_has_gravity; }
    const float* getGravity() const { return m_gravity; }
    void applyStratifiedInitialCondition(const Blast::Stratified3DParams& strat);

    // Object Adders (3D Primitives)
    void addBoxObject(int obj_id, float pos_x, float pos_y, float pos_z,
                      float size_x, float size_y, float size_z,
                      float vel_x, float vel_y, float vel_z,
                      float angular_vel_x, float angular_vel_y, float angular_vel_z,
                      float density, float E, float nu,
                      float yield_stress, float hardening, float failure_strain = 0.25f,
                      float tensile_failure_stress = 600.0e6f, int ppc = 8,
                      MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                      MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                      float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                      float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f);

    void addSphereObject(int obj_id, float pos_x, float pos_y, float pos_z, float radius, float inner_radius,
                         float vel_x, float vel_y, float vel_z,
                         float angular_vel_x, float angular_vel_y, float angular_vel_z,
                         float density, float E, float nu,
                         float yield_stress, float hardening, float failure_strain = 0.25f,
                         float tensile_failure_stress = 600.0e6f, int ppc = 8,
                         MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                         MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                         float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                         float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f);

    void addSphereObject(int obj_id, float pos_x, float pos_y, float pos_z, float radius,
                         float vel_x, float vel_y, float vel_z,
                         float angular_vel_x, float angular_vel_y, float angular_vel_z,
                         float density, float E, float nu,
                         float yield_stress, float hardening, float failure_strain = 0.25f,
                         float tensile_failure_stress = 600.0e6f, int ppc = 8,
                         MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                         MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                         float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                         float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f) {
        addSphereObject(obj_id, pos_x, pos_y, pos_z, radius, 0.0f, vel_x, vel_y, vel_z, angular_vel_x, angular_vel_y, angular_vel_z, density, E, nu, yield_stress, hardening, failure_strain, tensile_failure_stress, ppc, particle_dist, boundary_fill, rot_x, rot_y, rot_z, clip_z_min, clip_z_max);
    }

    void addCylinderObject(int obj_id, float pos_x, float pos_y, float pos_z,
                           float radius, float inner_radius, float height,
                           float vel_x, float vel_y, float vel_z,
                           float angular_vel_x, float angular_vel_y, float angular_vel_z,
                           float density, float E, float nu,
                           float yield_stress, float hardening, float failure_strain = 0.25f,
                           float tensile_failure_stress = 600.0e6f, int ppc = 8,
                           MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                           MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                           float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                           float clip_z_min = -1.0e30f, float clip_z_max = 1.0e30f);

    void addSTLObject(int obj_id, const std::string& stl_filepath,
                      float pos_x, float pos_y, float pos_z,
                      float scale_x, float scale_y, float scale_z,
                      float vel_x, float vel_y, float vel_z,
                      float angular_vel_x, float angular_vel_y, float angular_vel_z,
                      float density, float E, float nu,
                      float yield_stress, float hardening, float failure_strain = 0.25f,
                      float tensile_failure_stress = 600.0e6f, int ppc = 8,
                      MPMParticleDistribution particle_dist = MPMParticleDistribution::Cartesian,
                      MPMBoundaryFilling boundary_fill = MPMBoundaryFilling::Stairstepped,
                      const std::string& voxelization_method = "watertight_raycast",
                      float rot_x = 0.0f, float rot_y = 0.0f, float rot_z = 0.0f,
                      const std::string& origin_mode = "Center");

    void addParticleDirect(const MPMParticle3D& particle) {
        m_particles.push_back(particle);
    }

    void addParticlesDirect(const std::vector<MPMParticle3D>& particles) {
        m_particles.insert(m_particles.end(), particles.begin(), particles.end());
    }

    // Simulation Step
    void step(float cfl = 0.6f);
    void stepWithDt(float dt, bool run_p2g = true);
    float computeStepSize(float cfl = 0.6f) const;

    // Getters & Telemetry
    std::vector<MPMParticle3D>& getParticles() { return m_particles; }
    const std::vector<MPMParticle3D>& getParticles() const { return m_particles; }
    MPMVTKSnapshot3D extractVTKSnapshot(bool has_vel = true, bool has_stress = true, bool has_strain = true, bool has_damage = true, bool has_temp = true, bool has_pressure = true, bool has_material_id = true, bool has_object_id = true, bool has_particle_density = true, const MPMVTKDiagFlags& diag = MPMVTKDiagFlags{}) const;
    void extractDensityGrid(std::vector<float>& out_counts, std::vector<float>& out_density,
                            int i_start = 0, int i_end = 0,
                            int j_start = 0, int j_end = 0,
                            int k_start = 0, int k_end = 0,
                            int stride = 1) const;

    std::vector<MaterialTable3D>& getMaterialTables() { return m_material_tables; }
    const std::vector<MaterialTable3D>& getMaterialTables() const { return m_material_tables; }
    const MaterialTable3D& getMaterialTable(int object_id) const {
        if (object_id >= 0 && object_id < static_cast<int>(m_material_tables.size())) {
            return m_material_tables[object_id];
        }
        static MaterialTable3D default_mat{};
        return default_mat;
    }
    void setMaterialTable(int object_id, const MaterialTable3D& mat) {
        if (object_id >= static_cast<int>(m_material_tables.size())) {
            m_material_tables.resize(object_id + 1);
        }
        m_material_tables[object_id] = mat;
        m_material_tables[object_id].synchronizePillars();
        if (m_material_tables[object_id].cell_dx <= 0.0f) {
            m_material_tables[object_id].cell_dx = m_dx;
        }
        initMaterialHeterogeneity(object_id);
    }

    std::vector<MPMGridNode3D>& getGrid() { return m_grid; }
    const std::vector<MPMGridNode3D>& getGrid() const { return m_grid; }
    int getNx() const { return m_nx; }
    int getNy() const { return m_ny; }
    int getNz() const { return m_nz; }
    float getDx() const { return m_dx; }
    float getDy() const { return m_dy; }
    float getDz() const { return m_dz; }
    float getLastDt() const { return m_last_dt; }
    float getLastCFL() const { return m_last_cfl; }
    float getMaxVelocity() const { return m_last_v_max; }
    double getSimTime() const { return m_sim_time; }
    int getStepCount() const { return m_step_count; }

    void setGridNodeVelocity(size_t logical_node_idx, float vx, float vy, float vz) {
        const long long slot = getGridView().slotIndexFromLogical(logical_node_idx);
        if (slot < 0 || static_cast<size_t>(slot) >= m_grid.size()) return;
        const size_t node_idx = static_cast<size_t>(slot);
        if (m_grid[node_idx].m <= MPMGridNode3D::MIN_MASS) {
            m_grid[node_idx].m = 0.001f;
        }
        m_grid[node_idx].p[0] = m_grid[node_idx].m * vx;
        m_grid[node_idx].p[1] = m_grid[node_idx].m * vy;
        m_grid[node_idx].p[2] = m_grid[node_idx].m * vz;
        m_grid[node_idx].f_int[0] = 0.0f;
        m_grid[node_idx].f_int[1] = 0.0f;
        m_grid[node_idx].f_int[2] = 0.0f;
        m_grid[node_idx].f_ext[0] = 0.0f;
        m_grid[node_idx].f_ext[1] = 0.0f;
        m_grid[node_idx].f_ext[2] = 0.0f;
        for (int m = 0; m < m_num_materials; ++m) {
            if (m < static_cast<int>(m_mat_fields.size()) && node_idx < m_mat_fields[m].m.size()) {
                if (m_mat_fields[m].m[node_idx] <= MPMGridNode3D::MIN_MASS) {
                    m_mat_fields[m].m[node_idx] = m_grid[node_idx].m;
                }
                m_mat_fields[m].p[0][node_idx] = m_mat_fields[m].m[node_idx] * vx;
                m_mat_fields[m].p[1][node_idx] = m_mat_fields[m].m[node_idx] * vy;
                m_mat_fields[m].p[2][node_idx] = m_mat_fields[m].m[node_idx] * vz;
                m_mat_fields[m].v[0][node_idx] = vx;
                m_mat_fields[m].v[1][node_idx] = vy;
                m_mat_fields[m].v[2][node_idx] = vz;
                m_mat_fields[m].f_int[0][node_idx] = 0.0f;
                m_mat_fields[m].f_int[1][node_idx] = 0.0f;
                m_mat_fields[m].f_int[2][node_idx] = 0.0f;
            }
        }
    }

    void setGridKinematicsCallback(std::function<void(float dt)> cb) { m_grid_kinematics_callback = std::move(cb); }

    // Discrete Element (DEM) Contact & Non-Penetration Pipeline
    void setDemContact(bool enable, float friction = 0.20f, float restitution = 0.0f, float scale = 1.0f,
                       MPMDEMContactMode mode = MPMDEMContactMode::GasSolidOnly, float v_threshold = 1.0f) {
        m_enable_dem_contact = enable;
        m_dem_friction = friction;
        m_dem_restitution = restitution;
        m_dem_contact_scale = scale;
        m_dem_contact_mode = mode;
        m_dem_velocity_threshold = v_threshold;
    }
    bool getEnableDemContact() const { return m_enable_dem_contact; }
    float getDemFriction() const { return m_dem_friction; }
    float getDemRestitution() const { return m_dem_restitution; }
    float getDemContactScale() const { return m_dem_contact_scale; }
    MPMDEMContactMode getDemContactMode() const { return m_dem_contact_mode; }
    float getDemVelocityThreshold() const { return m_dem_velocity_threshold; }
    void setDemContactMode(MPMDEMContactMode mode) { m_dem_contact_mode = mode; }
    void setDemVelocityThreshold(float v_thresh) { m_dem_velocity_threshold = v_thresh; }

    // Multi-Velocity Field (Bardenhagen) Contact Pipeline
    void setContactMethod(MPMContactMethod method);
    MPMContactMethod getContactMethod() const { return m_contact_method; }
    void setObjectMaterialMapping(const std::vector<int>& obj_to_mat, int num_materials);
    // Enable/disable automatic tying of initially touching, rigid-body co-moving velocity fields (default: on).
    // Takes effect at the next setObjectMaterialMapping() call.
    void setInitialContactTie(bool enable) { m_initial_contact_tie = enable; }
    int getNumInitialContactTies() const { return m_num_tied_pairs; }
    int getNumMaterials() const { return m_num_materials; }

    // Thermo-Mechanical Bonding, Frictional Heating & Thermal Conduction Toggles
    void setImpactWelding(bool enable) { m_enable_impact_welding = enable; }
    bool getEnableImpactWelding() const { return m_enable_impact_welding; }
    void setFrictionalHeating(bool enable) { m_enable_frictional_heating = enable; }
    bool getEnableFrictionalHeating() const { return m_enable_frictional_heating; }
    void setThermalConduction(bool enable) { m_enable_thermal_conduction = enable; }
    bool getEnableThermalConduction() const { return m_enable_thermal_conduction; }
    void setCrackSplitting(bool enable) { m_enable_crack_splitting = enable; }
    bool getEnableCrackSplitting() const { return m_enable_crack_splitting; }
    bool hasAnyCrackSplittingEnabled() const {
        if (m_enable_crack_splitting) return true;
        for (const auto& mt : m_material_tables) {
            if (mt.enable_crack_splitting == 1) return true;
        }
        return false;
    }
    void setFormulation(MPMFormulation f) { m_formulation = f; m_tl_initialized = false; }
    MPMFormulation getFormulation() const { return m_formulation; }
    bool hasAnyTLMPM() const {
        if (m_formulation == MPMFormulation::TotalLagrangian) return true;
        for (const auto& mat : m_material_tables) {
            if (mat.mpm_formulation == static_cast<int>(MPMFormulation::TotalLagrangian)) return true;
        }
        return false;
    }

    // Retained for backward API compatibility (Clean Single-Grid Continuum Contact)
    void setSdfBarrier([[maybe_unused]] bool enable = false,
                       [[maybe_unused]] float restitution = 0.10f,
                       [[maybe_unused]] float friction = 0.25f,
                       [[maybe_unused]] float skin = 0.15f) {}
    bool getEnableSdfBarrier() const { return false; }
    float getSdfBarrierRestitution() const { return 0.0f; }
    float getSdfBarrierFriction() const { return 0.0f; }
    float getSdfBarrierSkin() const { return 0.0f; }

    void particleToGrid();
    void storeFSIForces();
    void restoreFSIForces();
    void clearFSIForces();
    void evaluateDEMContact(float dt);
    void updateFragmentClusters();
    void initMaterialHeterogeneity(int obj_id);
    void seedMottGradyFragments(int obj_id);

    void setDeferFVErosionToCoupler(bool defer) { m_defer_fv_erosion_to_coupler = defer; }
    bool getDeferFVErosionToCoupler() const { return m_defer_fv_erosion_to_coupler; }

    // Single material-point constitutive driver (V&V unit level): advances ONE particle through the
    // genuine production stress update with a prescribed velocity gradient L over dt. Used by
    // blast_verify to exercise the exact constitutive code path without grid transfer noise.
    void driveMaterialPoint(MPMParticle3D& p, float dt, const float L[3][3], const MaterialTable3D& mat) {
        updateParticleStress(p, dt, L, mat, -1.0f);
    }

private:
    void updateGridKinematics(float dt);
    void applyGridThermalConduction(float dt);
    void gridToParticle(float dt);
    void updateStressState(float dt);
    void gridToParticleAndStress(float dt);
    template <bool FUSE_STRESS>
    void gridToParticleInternal(float dt);
    void updateParticleStress(MPMParticle3D& p, float dt, const float L[3][3], const MaterialTable3D& mat, float ep_smoothed = 0.0f, float p_proj_sup = 0.0f, float p_proj_val = 0.0f);
    void syncMaterialFieldAllocation(size_t num_nodes);

    // Shape Function Evaluators (1D & 3D)
    float evalLinear_S(float x_p, float x_i, float h) const;
    float evalLinear_dS(float x_p, float x_i, float h) const;

    float evalGIMP_S(float x_p, float x_i, float h, float l_p) const;
    float evalGIMP_dS(float x_p, float x_i, float h, float l_p) const;

    float evalBSpline_S(float x_p, float x_i, float h) const;
    float evalBSpline_dS(float x_p, float x_i, float h) const;

    float evalCubicBSpline_S(float x_p, float x_i, float h) const;
    float evalCubicBSpline_dS(float x_p, float x_i, float h) const;

    float evalWendland_C2(float r, float R_supp) const;

    int m_nx{32};
    int m_ny{32};
    int m_nz{32};
    int m_ntx{4};
    int m_nty{4};
    int m_ntz{4};
    bool m_sparse_grid_mode{false};
    bool m_defer_fv_erosion_to_coupler{false};
    mutable size_t m_tile_capacity{0};
    mutable std::vector<int> m_tile_table;
    mutable std::vector<uint64_t> m_tile_hash_keys;
    mutable std::vector<int> m_tile_hash_vals;
    mutable uint32_t m_tile_hash_mask{0};
    mutable std::vector<size_t> m_active_tiles;
    float m_dx{0.01f};
    float m_dy{0.01f};
    float m_dz{0.01f};
    float m_xmin{0.0f};
    float m_ymin{0.0f};
    float m_zmin{0.0f};
    float m_gravity[3]{0.0f, 0.0f, 0.0f};
    bool m_has_gravity{false};

    MPMTransferScheme m_transfer_scheme{MPMTransferScheme::GIMP};
    MPMVelocityScheme m_velocity_scheme{MPMVelocityScheme::APIC};
    MPMTimeIntegrationScheme m_time_scheme{MPMTimeIntegrationScheme::Leapfrog};
    float m_flip_blend{0.95f};
    bool m_smooth_plastic_strain{true};
    float m_nonlocal_radius{0.0f};
    bool m_enable_impact_welding{false};
    bool m_initial_contact_tie{true};
    int m_num_tied_pairs{0};
    std::vector<unsigned int> m_tie_mask;   // per-field bit mask of tied fields (see initial_contact_tie.hpp)
    bool m_enable_frictional_heating{false};
    bool m_enable_thermal_conduction{false};
    bool m_enable_crack_splitting{false};
    bool m_dfgs_active_this_step{false};
    std::vector<DFGSNode3D> m_dfgs_grid;
    MPMFormulation m_formulation{MPMFormulation::UpdatedLagrangian};
    bool m_tl_initialized{false};
    std::vector<TLMPMBodyInfo3D> m_tl_bodies;
    std::vector<TLMPMRefNode3D> m_tl_ref_grid;
    std::vector<TLMPMDFGSNode3D> m_tl_dfgs;
    std::vector<TLMPMParticleState3D> m_tl_particles;
    std::vector<float> m_tl_spatial_mp;
    std::vector<std::vector<float>> m_mat_tl_mp;

    void dfgsClearGrid();
    void dfgsScatterSplitParticles();
    bool runDFGSSplitPassCPU(float dt, float avg_p_mass);
    void ensureTLMPMInitialized();
    void tlClearRefGrid();
    void tlParticleToRefGrid(bool include_gravity);
    void tlComputeRefInternalAccel(float avg_p_mass);
    void tlGatherInternalForcesToParticles();
    void tlExtractSpatialContactImpulse(float dt);
    void tlScatterContactImpulseToRefGrid(float dt);
    void tlUpdateRefGrid(float dt, float avg_p_mass);
    void tlGridToParticleAndStress(float dt);
    bool m_enable_dem_contact{false};
    float m_dem_friction{0.20f};
    float m_dem_restitution{0.0f};
    float m_dem_contact_scale{1.0f};
    MPMDEMContactMode m_dem_contact_mode{MPMDEMContactMode::GasSolidOnly};
    float m_dem_velocity_threshold{1.0f};
    std::vector<int> m_dem_cell_head;
    std::vector<int> m_dem_particle_next;

    MPMBoundaryCondition3D m_bc_x_min{MPMBoundaryCondition3D::Sticky};
    MPMBoundaryCondition3D m_bc_x_max{MPMBoundaryCondition3D::Sticky};
    MPMBoundaryCondition3D m_bc_y_min{MPMBoundaryCondition3D::Sticky};
    MPMBoundaryCondition3D m_bc_y_max{MPMBoundaryCondition3D::Sticky};
    MPMBoundaryCondition3D m_bc_z_min{MPMBoundaryCondition3D::Sticky};
    MPMBoundaryCondition3D m_bc_z_max{MPMBoundaryCondition3D::Sticky};
    LysmerDashpotParams m_lysmer_params;

    struct MPMGatheredKinematics3D {
        float target_v[3]{0.0f, 0.0f, 0.0f};
        float B_new[3][3]{{0,0,0},{0,0,0},{0,0,0}};
        float L_new[3][3]{{0,0,0},{0,0,0},{0,0,0}};
        float ep_smoothed{0.0f};
        float q_fric{0.0f};
        float t_interp{0.0f};
        float dt_cond{0.0f};
        float p_proj_val{0.0f};
        float p_proj_sup{0.0f};
    };
    MPMGatheredKinematics3D gatherParticleKinematics(const MPMParticle3D& p, float dt) const;
    MPMGatheredKinematics3D gatherParticleKinematicsBardenhagen(const MPMParticle3D& p, float dt) const;

    struct MPMGridMaterialField3D {
        std::vector<float> m;
        std::vector<float> p[3];
        std::vector<float> f_int[3];
        std::vector<float> v[3];
        std::vector<float> dv[3];
    };
    std::vector<MPMGridMaterialField3D> m_mat_fields;
    MPMContactMethod m_contact_method{MPMContactMethod::SingleVelocity};
    int m_num_materials{1};
    std::vector<int> m_object_to_mat;
    std::vector<int> m_mat_to_obj;

    void particleToGridBardenhagen();
    void updateGridKinematicsBardenhagen(float dt);
    void gridToParticleAndStressBardenhagen(float dt);

    std::vector<MaterialTable3D> m_material_tables;
    mutable std::vector<MPMGridNode3D> m_grid;
    std::vector<MPMParticle3D> m_particles;
    std::vector<MPMParticleAux3D> m_aux_states;
    std::vector<float> m_f_ext_fsi;
    std::vector<MPMDetonator3D> m_detonators;
    void ensureAuxParticleStates();

    float m_last_dt{0.0f};
    float m_last_cfl{0.3f};
    mutable float m_last_v_max{0.0f};
    double m_sim_time{0.0};
    int m_step_count{0};
    bool m_terminated{false};
    std::function<void(float dt)> m_grid_kinematics_callback;
};

} // namespace Blast

#endif // MPM_SOLVER_3D_HPP
