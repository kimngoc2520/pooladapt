# Initial versus updated Pareto comparison

The Initial Pareto was created before P5b. Its all-points frontier was: Fixed Prefix-10, Fixed Prefix-20, Current PoolAdapt OP2. Because every Initial Pareto point was deployable, its non-oracle frontier was also: Fixed Prefix-10, Fixed Prefix-20, Current PoolAdapt OP2. The updated all-points frontier is: Fixed Prefix-10, Level A* OP1, Level A* OP2; the updated non-oracle frontier is: Fixed Prefix-10, Fixed Prefix-20, Level B OP2.

Before P5b, Levels A, A*, B, C, and D were PENDING. After P5b part 1, A/A*/B/C at OP1 and OP2 were added with status `exploratory_owner_authorized_group_approval_pending`. Level D was not duplicated or upgraded: it is the existing Current PoolAdapt OP1/OP2 point and keeps its P5a status. Added points: Level A OP1, Level A* OP1, Level B OP1, Level C OP1, Level A OP2, Level A* OP2, Level B OP2, Level C OP2.

Points moving between the initial all-points dominated/frontier classifications: Fixed Prefix-20, Current PoolAdapt OP2. The change follows from expanding the alternative set; at equal cost, oracle points trivially dominate lower-realized-quality alternatives. It must not be read as an improvement of the controller.

Remaining items: cost-matched null points are PENDING because no per-target expected-null mean nDCG and mean K were supplied; latency and candidate-pair cost are UNAVAILABLE for Development because known artifacts are TEST-derived and were not opened. Missing approvals/provenance: all OP-dependent outputs remain owner-authorized and exploratory with group approval pending; P3 provenance records Current A1 operating-point status, but no new controller provenance or prediction was created here.
