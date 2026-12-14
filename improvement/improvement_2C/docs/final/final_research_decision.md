# Final research closure / Kết luận đóng nghiên cứu

**CLOSED_WITH_INCONCLUSIVE_FINDINGS. No learned selector is accepted for deployment or advancement.** Technical labeling, bounded feasibility and both model pilots are complete; scientific evidence remains inconclusive. An oracle feasibility GO authorized the bounded learning pilot only. It never established learnability.

| Family | Comparison | Mean Δ nDCG | 95% CI | Raw p | Holm p | Improved / harmed / same |
| --- | --- | --- | --- | --- | --- | --- |
| 2C.4 | M3 − FixedPrefix20 | 0.002416200 | [-0.002759755, 0.007950510] | 0.383562 | 0.767123 | 13/12/622 |
| 2C.4 | M3 − M2 | 0.001698582 | [-0.003310346, 0.007050237] | 0.545345 | 0.767123 | 10/12/625 |
| 2C.4B | W-M3 − FixedPrefix20 | 0.003096679 | [-0.002454218, 0.009065634] | 0.304370 | 0.608739 | 15/12/620 |
| 2C.4B | W-M3 − M3 | 0.000680480 | [-0.002861067, 0.004505002] | 0.731727 | 0.731727 | 5/3/639 |
| 2C.4B | W-M3 − W-M2 | 0.002931893 | [-0.000991793, 0.007528485] | 0.189881 | 0.569643 | 10/9/628 |

The practical baseline threshold is 0.005 nDCG@10. All five registered confidence intervals include zero; each within-family Holm result is nonsignificant. W-M3 gains 0.003097 over Prefix, below the point practical threshold, and 0.000680 over M3. Weighting changes 475 swaps to 510, including 68 newly swapped queries and 33 ceased swaps: the net increase is 35, with net 33 neutral and 2 positive swaps. It does not establish improved useful-candidate identification. The W-M3 versus W-M2 comparison does not establish a pool-aware benefit. M1 has a higher point estimate but was not a registered promotion candidate.

**ĐÓNG VỚI BẰNG CHỨNG CHƯA KẾT LUẬN. Không chấp nhận bộ chọn đã học để triển khai hoặc tiến bước.** Hoàn thành kỹ thuật không đồng nghĩa với xác nhận đóng góp hiệu quả. Oracle chỉ cho thấy dư địa trên TRAIN. Cả năm khoảng tin cậy chứa 0; hiệu chỉnh Holm theo hai họ so sánh riêng không hỗ trợ tuyên bố cải thiện. W-M3 tăng số swap chủ yếu bằng các thay đổi có utility bằng 0; chưa chứng minh lợi ích đặc trưng pool-aware. Không chọn M1 sau khi xem kết quả.

## Intended handoff, not verified implementation

S0 static Prefix, S1 static Full and S3 agentic incremental may proceed under the intended separate plan without an accepted learned selector. S2 static learned and S4 agentic learned remain unavailable. AG5.2 integration is deferred and NOT_AUTHORIZED. This is a planning handoff; the parallel Improvement3 worktree was never accessed.

Theo kế hoạch bàn giao, S0/S1/S3 không cần bộ chọn học được chấp nhận; S2/S4 chưa khả dụng. Không thực hiện AG5.2, không xác minh cài đặt của Improvement3. Independent VALIDATION, TEST and cross-domain learned-selector evaluation are NOT_EXECUTED. Future experiments require a separate protocol and authorization.

See [machine-readable closure](research_closure.json), [claims matrix](claims_evidence_matrix.md), [reproduction guide](reproduction_guide.md) and both full reports. Historical scientific artifacts are unchanged. The sole historical-file exception is the explicitly requested README navigation update; original bytes are archived and the impact on old freeze guards is disclosed.
