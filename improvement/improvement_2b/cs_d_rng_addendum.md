# CS-D v4 — RNG Addendum v1 (pre-execution clarification)

**Trạng thái:** PROPOSED — owner approval/date trước khi sử dụng.  
**Áp dụng cho:** CS-D v4 frozen protocol SHA-256 `9bfa8f7032280fdc54335560529ed24cfc4f6da725748267c6ce016df7c02d97` và implementation plan SHA-256 `2d1d7cfca3a37927049f048bf2f2f338cc59117dbecb968112456212263a2e37`.

## 0. Governance và thứ bậc tài liệu

- Giữ nguyên tuyệt đối ba frozen artifacts hiện có: frozen protocol v4, frozen manifest và implementation plan. Không ghi đè, chỉnh sửa hoặc tính lại hash của các file này.
- Tài liệu này là clarification độc lập trước execution; không tạo protocol version mới và không thay đổi hypothesis, features, windows, rules, statistical families, metrics hoặc decision criteria.
- **Trong phạm vi RNG (Random-T và bảng stream), addendum này có hiệu lực ưu tiên hơn mô tả RNG trong implementation plan; implementation plan không bị sửa.** Xung đột ở các phần khác giữa protocol, plan và addendum phải dừng và báo owner.
- Khi chạy, manifest phải ghi đường dẫn và SHA-256 của addendum này, trạng thái approval và deviation đã khai báo.
- Chỉ áp dụng sau khi owner ghi approval và ngày phê duyệt. Trước thời điểm đó, trạng thái vẫn là PROPOSED.

## 1. Sửa đổi hẹp đối với §7.4 — Baseline và Random

Đoạn dưới đây thay thế phần mô tả RNG/sampling Random-T trong §7.4 để làm rõ cách sinh RNG; các phần khác của §7.4 và protocol v4 giữ nguyên:

### 7.4. Baseline và Random

Với từng T: Fixed Prefix-T; Random-T chọn m candidate **không hoàn lại** trong cùng cửa sổ, sau khi loại candidate thuộc Prefix-10. Dùng seed 0–4. Cách tạo RNG độc lập theo `(window, query_id, T, seed)` được quy định đầy đủ tại §8.1; không dùng `SeedSequence(20261205)` cho Random-T.

Random selection phải deterministic theo `(window, query_id, T, seed)`, độc lập với thứ tự duyệt query và thứ tự thực thi song song. Tập candidate đầu vào phải được sắp xếp ổn định theo `candidate_id` trước sampling. Ghi seed, key, entropy và selected candidate IDs vào output/manifest.

Random báo cáo mean và SD qua 5 seed; không gộp SD qua seed với biến thiên qua query. Giá trị Random theo query dùng để so sánh là trung bình metric của query đó qua 5 seed. Paired query bootstrap so sánh rule với vector mean-per-query này; SD qua seed được báo cáo riêng như seed sensitivity.


## 2. RNG clarification — nội dung đầy đủ

### 8.1. RNG clarification — pre-execution clarification

**Trạng thái:** PROPOSED — owner xác nhận và ghi ngày trước khi sử dụng.  
**Phạm vi:** Làm rõ cách sinh RNG cho Random-T và ánh xạ stream cho bootstrap/permutation. Không thay đổi hypothesis, feature, window, rule, họ Holm, tiêu chí quyết định hoặc metric. Không sửa các frozen artifacts đã được tạo trước đó. Nếu nội dung mục này xung đột với protocol/implementation plan đã freeze, phải dừng và báo owner; không tự chọn một quy ước.

#### A. Random-T: RNG độc lập theo `(window, query_id, T, seed)`

- `query_id` dùng đúng chuỗi trong `candidate_features.csv`, không ép kiểu.
- Áp dụng cho `W ∈ {W50, W100}`, `T ∈ {15, 20, 30}` và `seed ∈ {0, 1, 2, 3, 4}`. T=10 có `m=0`, không cần sampling.
- Tạo key chính xác:

```python
key = f"cs_d_v4|random|window={W}|query={query_id}|T={T}|seed={seed}"
digest = hashlib.sha256(key.encode("utf-8")).digest()
entropy = int.from_bytes(digest[:16], "big")
rng = numpy.random.default_rng(entropy)
```

- Tập đầu vào gồm **mọi candidate trong cửa sổ**, kể cả candidate thiếu một retriever, sau khi loại Prefix-10.
- Sắp xếp candidate theo `candidate_id` tăng dần, so sánh chuỗi.
- Lấy mẫu không hoàn lại bằng random priorities:

```python
u = rng.random(n)
order = numpy.argsort(u, kind="stable")
selected = candidates[order[:m]]
```

Trong đó `n` là số candidate đủ điều kiện trong cửa sổ và `m = T - 10`.

- Mỗi tổ hợp `(W, query_id, T, seed)` tạo một Generator mới; không chia sẻ Generator giữa các query, T, seed hoặc window.
- Không lấy mẫu lồng giữa các T.
- Không dùng `SeedSequence(20261205)` cho Random-T.
- Ghi `key`, `entropy` và danh sách selected candidate IDs cho từng tổ hợp.
- Cách lấy mẫu phải độc lập với thứ tự duyệt query và thứ tự thực thi song song.

#### B. Bootstrap/permutation: named stream mapping

Mỗi stream được tạo trực tiếp từ entropy gốc `20261205` và tuple `spawn_key`; không phụ thuộc thứ tự thực thi:

```python
rng = numpy.random.default_rng(
    numpy.random.SeedSequence(
        20261205,
        spawn_key=(level, proc, split, item)
    )
)
```

| Trường | Giá trị |
|---|---|
| `level` | `1` = Level 1 enrichment; `2` = Level 2 W50 primary; `3` = Level 2 W100 exploratory |
| `proc` | `1` = bootstrap CI; `2` = sign-flip permutation; `3` = bootstrap rule vs Random-mean (chỉ Level 2) |
| `split` | `0` = ALL; `1` = TRAIN; `2` = VALIDATION |
| `item` — Level 1 | `abs_disp` = 0; `signed_disp` = 1; `local_rrf_margin` = 2 |
| `item` — Level 2 | `rule_idx * 3 + budget_idx`; `rule_idx`: R1=0, R2=1, R3=2; `budget_idx`: T=15→0, T=20→1, T=30→2; tổng item 0–8 |

Quy ước thứ tự và phạm vi:

1. Level 1 item order: `abs_disp`, `signed_disp`, `local_rrf_margin`.
2. Level 2 item order: R1-T15, R1-T20, R1-T30, R2-T15, R2-T20, R2-T30, R3-T15, R3-T20, R3-T30.
3. Level 1 dùng `proc=1,2`; Level 2 dùng `proc=1,2,3`. `proc=3` chỉ dùng cho bootstrap rule-vs-Random-mean, không tạo permutation stream.
4. Mỗi tổ hợp `(level, proc, split, item)` có một Generator mới; không tái sử dụng Generator.
5. Query eligible phải được sắp xếp tăng dần theo `query_id` (so sánh chuỗi); `n` là số query eligible của phép so sánh.
6. Bootstrap: đúng một lần gọi `idx = rng.integers(0, n, size=(10000, n))`; mỗi hàng là một bootstrap sample.
7. Permutation: đúng một lần gọi `signs = rng.integers(0, 2, size=(10000, n)) * 2 - 1`; mỗi hàng là một sign-flip permutation.
8. Các phân tích TRAIN/VALIDATION là kiểm tra nhất quán nội bộ; chỉ ALL thuộc các họ kiểm định chính theo §7.6–§7.7. Không đưa TRAIN/VALIDATION vào Holm family chính.
9. Các stream chỉ được tạo cho phép phân tích thực sự được protocol yêu cầu. Không tự thêm resampling stream cho bảng mô tả hoặc phân tích khác.

#### C. Kiểm tra RNG bắt buộc

**Step 0:**

1. Cùng key Random-T phải tạo cùng lựa chọn khi gọi lặp lại.
2. Đảo thứ tự duyệt query và thứ tự tổ hợp không làm thay đổi lựa chọn Random-T.
3. Mỗi lựa chọn có đúng `m` candidate, không trùng, thuộc cửa sổ và không thuộc Prefix-10.
4. Trên toàn bộ query, các seed 0–4 không được tạo cùng một tập lựa chọn cho tất cả tổ hợp.
5. Tập `spawn_key` được sử dụng phải không trùng lặp.
6. Bootstrap/permutation phải tái lập khi chạy lại cùng cấu hình.

**Audit sau chạy:** lưu và kiểm tra key/entropy Random-T, selected IDs, các `spawn_key` đã dùng và kết quả tái lập.

#### D. Ghi nhận trong kết quả

`results/cs_d/manifest.json` phải ghi:

- Đường dẫn và SHA-256 của tài liệu protocol có chứa mục §8.1 này.
- `rng_clarification.status = "pre-execution clarification (RNG derivation and stream table)"`.
- `rng_clarification.owner_approval_date`.
- Random-T key formula, digest/entropy derivation, sampling algorithm và seed set.
- SeedSequence entropy, `spawn_key` mapping, stream names/membership và số stream thực tế được sử dụng.
- `deviations`: một mục mô tả clarification này, ghi rõ: "no change to hypothesis, features, windows, rules, statistical families or decision criteria".

Nếu toàn bộ yêu cầu khác đều đạt, trạng thái cuối phải là `COMPLETED_WITH_DEVIATIONS`, không phải `COMPLETED`, vì có pre-execution clarification đã khai báo.


## 3. Deviation record bắt buộc

Trong `results/cs_d/manifest.json`, ghi:

- `rng_addendum.path`
- `rng_addendum.sha256`
- `rng_addendum.status = "pre-execution clarification (RNG derivation and stream table)"`
- `rng_addendum.owner_approval_date`
- `deviations`: một mục mô tả addendum này và ghi rõ: `"no change to hypothesis, features, windows, rules, statistical families or decision criteria"`.

Nếu toàn bộ yêu cầu khác đều đạt, trạng thái cuối là `COMPLETED_WITH_DEVIATIONS`, không phải `COMPLETED`.

## 4. Trạng thái

**PROPOSED — chưa được phép chạy cho đến khi owner approval/date được ghi nhận.**
