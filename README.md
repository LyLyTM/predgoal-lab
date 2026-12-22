# predgoal-lab — Khi nào mục tiêu dự báo đổi can thiệp tiếp theo?

Mô phỏng chính xác (Fraction, thư viện chuẩn thuần) câu hỏi: trên một DAG
Gaussian tuyến tính đã biết, nếu mục tiêu dự báo là tổ hợp
`g(t) = (1-t)·X_a + t·X_b` với trọng số ưu tiên `t ∈ [0,1]`, thì can thiệp
`do(X_i)` nào tối thiểu hoá phương sai dự báo — và đáp án đổi bao nhiêu lần
khi `t` quét qua khoảng ưu tiên?

Lấy cảm hứng từ abstract arXiv:2612.35324 ("When Does the Prediction Goal
Change the Next Intervention?", Cooper & Velasquez, nộp 21/12/2026). Chỉ đọc
abstract nên đây là bản tái dựng tường minh, không phải tái lập bài báo:
hệ số DAG hữu tỉ, hiệp phương sai chính xác
`Σ = (I-B)⁻¹ diag(d) (I-B)⁻ᵀ`, can thiệp cắt cạnh vào + triệt tiêu nhiễu,
quan sát là điều kiện hoá Gaussian. Menu can thiệp loại hai nút đầu ra
(can thiệp thẳng vào đầu ra cho phương sai 0 tầm thường ở hai đầu).
Phương sai mục tiêu của mỗi ứng viên là một đa thức bậc hai chính xác theo
`t`, nên giao điểm, chứng chỉ ổn định và regret đều tính đúng; float chỉ
dùng cho trung bình hình học và vị trí nghiệm (được kiểm chứng bằng đánh
giá Fraction hai phía).

## Phát hiện chính (benchmark 8 bảng, ~33 giây)

- **Thắng hai đầu, thua ở giữa là chuyện thường**: ví dụ tay — `do(X0)`
  thắng tại `t=0` (4,500) và `t=1` (12,750) nhưng thua `do(X3)` ở giữa
  (3,312 so 2,375 tại `t=1/2`), hai giao điểm tại `t≈0,4097` và `0,758`.
  Census 200 menu ngẫu nhiên: 36/200 menu (18%) có ứng viên thắng cả hai
  đầu nhưng thua ở giữa; số lần đổi người thắng trung bình 1,58, tối đa 6.
- **Cặp ứng viên giao nhau hai lần** trong 15,1% cặp (can thiệp) và 22,9%
  (quan sát); 25,1% cặp đảo hạng giữa hai đầu khoảng — chỉ đổi ưu tiên đã
  đủ đảo một phần tư số cặp.
- **Kiểm định hai đầu không an toàn, kiểm định margin quá bảo thủ, kiểm
  định sắc (sharp) ở giữa**: trên khoảng `[1/4, 3/4]`, kiểm định hai đầu
  chứng nhận 98/200 menu nhưng 9 chứng nhận sai; kiểm định sắc chính xác
  (min của hiệu bậc hai ≥ 0) chứng nhận đúng 89/200; kiểm định margin
  Lipschitz chỉ chứng nhận 31/200. Trên `[0,1]`: 71 (17 sai) / 54 / 4.
  Hướng khớp định tính abstract (kiểm định sắc chứng nhận nhiều hơn hẳn
  margin đơn giản: 52/64 so 33 ở bài báo).
- **Giả định sai ưu tiên rất đắt**: chọn can thiệp theo `t=0` trong khi `t`
  thật quét đều cho phương sai trung bình gấp 2,02 lần oracle (p90 3,22,
  max 83,4); giả định `t=1/2` (ưu tiên bằng nhau) giảm còn 1,48 lần
  (p90 2,02) — bằng nhau là giả định an toàn nhất nhưng vẫn xa oracle.
- **Tối ưu phương sai của tổng ≠ tối ưu từng đầu ra**: can thiệp tối ưu
  cho mục tiêu `(X_6+X_7)/2` có lỗi chuẩn hoá trung bình hình học trên
  chính hai đầu ra đích *tệ hơn* lựa chọn tối ưu đều 18,7% trung bình,
  và trên toàn bộ 4 đầu ra tệ hơn 32,6% — vì nó khai thác tương quan âm
  (hedging) để tổng nhỏ trong khi từng đầu ra vẫn lớn. Chỉ 35/200 menu
  đúng mẫu "đích tốt hơn, toàn bộ tệ hơn" của abstract; mẫu trội ở đây là
  hedging tương quan.
- **Quan sát thắng can thiệp cho dự báo thuần**: cùng menu, cùng người
  thắng 161/200, nhưng quan sát tốt hơn hẳn 121/200, phương sai trung
  bình bằng 0,895 lần can thiệp — thông tin chảy ngược lên tổ tiên, can
  thiệp thì không (can thiệp hạ lưu không giúp gì cho mục tiêu tổ tiên,
  quan sát hạ lưu thì có).
- **Chi phí đổi đáp án**: chọn theo lợi ích/chi phí khác người thắng thô
  80/200 menu, phương sai trung bình gấp 1,56 lần (max 19,8).
- **Thang đo đầu ra cũng đổi hạng**: mục tiêu `(X_a + s·X_b)/2`, `s` quét
  `1/4 → 4` đổi người thắng ở 107/200 menu, trung bình 1,09 lần đổi.

## Chạy

```bash
python3 -m unittest discover -s tests   # 17 test
python3 -m benchmarks.bench             # 8 bảng
```

## Cấu trúc

- `predgoal/core.py` — DAG Gaussian chính xác, can thiệp/quan sát, đa thức
  phương sai mục tiêu, giao điểm, ba kiểm định chứng chỉ, census seed.
- `tests/test_predgoal.py` — 17 test (hiệp phương sai tay, ví dụ
  thắng-hai-đầu-thua-giữa, tính an toàn của chứng chỉ, tổ tiên).
- `benchmarks/bench.py` — 8 bảng số liệu ở trên.

## Hướng tiếp (v0.2)

Đọc toàn văn đối chiếu định nghĩa kiểm định/menu thật của bài báo; mục
tiêu nhiều đầu ra trên simplex (đường gấp khúc thay đoạn thẳng); can
thiệp mềm (giảm nhiễu một phần); chi phí + ngân sách nhiều bước (chọn
chuỗi can thiệp); DAG học từ dữ liệu hữu hạn thay vì đã biết.

---

*English summary: exact Fraction simulation of how the optimal next
intervention on a known linear-Gaussian DAG changes as the prediction
goal (1-t)X_a + tX_b sweeps its priority interval. Each candidate's goal
variance is an exact quadratic in t. Winning at both ends but losing in
the middle occurs in 18% of random menus; endpoint stability checks are
unsound (9/98 false on [1/4,3/4]) while a sharp exact test certifies
89/200 menus vs 31/200 for a Lipschitz margin test; assuming the wrong
priority costs 1.48–2.02x oracle variance on average; optimising the
variance of a sum exploits negative correlation and worsens per-output
errors; observation beats intervention for pure prediction (0.895x).*
