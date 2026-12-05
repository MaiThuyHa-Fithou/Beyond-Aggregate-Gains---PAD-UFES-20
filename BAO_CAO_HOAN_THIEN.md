# Báo cáo hoàn thiện và kiểm tra gói PAD-UFES-20

Đã bổ sung đủ các đường dẫn trong cây thư mục yêu cầu. Gói phân tích sử dụng prediction đã cung cấp; không huấn luyện lại. Giấy phép mã nguồn: Apache-2.0 theo lựa chọn của tác giả.

## Kết quả đã xác minh

- 15 prediction CSV, mỗi file 460 dòng; 9 history, mỗi file 30 epoch; 3 manifest, mỗi file 2.298 dòng.
- Mỗi seed có 1.838 ảnh train và 460 ảnh validation, từ tập 1.373 bệnh nhân; không giao bệnh nhân giữa train và validation trong cùng seed.
- SHA-256 của manifest khớp giữa sáu mô hình trong từng seed. Các seed khác nhau có hash khác nhau, đúng với ba phân hoạch khác nhau.
- Giữ đủ 18 manifest nguồn, các history gốc, nguồn prediction và cả hai bộ D8 trong evidence/.
- Hoàn thành sáu bảng CSV, Hình 2–6 dạng PNG 300 dpi và PDF vector, cùng mã chạy lại phân tích.

## Chỉ số chẩn đoán tính lại

| Mô hình | Macro-F1 trung bình ± SD | CI 95% theo cụm bệnh nhân | Macro AUC trung bình |
|---|---:|---:|---:|
| D | 0.7205 ± 0.0071 | 0.6813–0.7498 | 0.9318 |
| D8 | 0.6917 ± 0.0254 | 0.6469–0.7236 | 0.9250 |
| DMA | 0.7532 ± 0.0269 | 0.7198–0.7784 | 0.9385 |

SD dùng mẫu số n−1 qua ba seed. CI sử dụng 10.000 bootstrap theo cụm bệnh nhân trong từng split rồi lấy trung bình ba split. Đây là repeated patient-group validation; không phải kết quả trên tập test độc lập. Table 4 trong gói chỉ gồm D/D8/DMA vì không có prediction của các baseline khác.

## So sánh cặp Macro-F1

| So sánh | Chênh lệch | CI 95% | p hoán vị | p Holm, ba so sánh thăm dò |
|---|---:|---:|---:|---:|
| DMA minus D | +0.0327 | +0.0041–+0.0650 | 0.0269 | 0.0538 |
| DMA minus D8 | +0.0615 | +0.0270–+0.1018 | 0.0006 | 0.0018 |
| D8 minus D | -0.0288 | -0.0666–+0.0054 | 0.0956 | 0.0956 |

Phân tích cặp chạy 10.000 bootstrap và 10.000 hoán vị bằng mã đã giao trước đó, giữ nguyên thứ tự RNG. Holm ở đây chỉ áp dụng ba so sánh đã cung cấp và được ghi rõ là thăm dò. Không đủ dữ liệu tái tạo họ 12 kiểm định của bản bài báo trước. Chênh lệch D+M+A−D chưa đạt p Holm <0,05 trong phân tích ba so sánh này.

## D8 và lịch sử huấn luyện

Chọn thống nhất bộ D8 từ d8_from_original_checkpoints theo lần xuất được yêu cầu, không chọn bản có AUC cao hơn. Hai bộ D8 có y_pred giống hệt nhau trong cả ba seed; xác suất khác nhau tối đa khoảng 0,0027–0,0041. Các chỉ số dựa vào nhãn và phân tích cặp không đổi giữa hai bộ; AUC/điểm vận hành có thể thay đổi nhẹ. Chưa có checkpoint hoặc audit xuất dự đoán để xác thực độc lập lịch sử train của D8.

History DMA đã đưa về bảy cột giống D8. train_loss/val_loss của DMA là loss riêng của chẩn đoán, không phải tổng loss đa nhiệm. Dữ liệu 26 cột gốc được giữ nguyên trong evidence/runs/.

## Các nội dung phải đối chiếu trước khi chốt bài

1. **Số trường metadata của D thực tế là 9**, được ghi trong sheet Cau_hinh của results.xlsx ở cả ba seed. Cấu hình hiện tại liệt kê 10 trường ứng viên nhưng không chứng minh cả 10 đã được dùng. D8 có 8 trường được ghi nhận. DMA có 8 trường được suy ra từ danh sách D đã lưu và quy tắc loại age; chưa có encoder hoặc log lịch sử xác nhận trực tiếp.
2. **Mã nguồn huấn luyện hiện tại chưa khớp quy tắc chọn checkpoint lịch sử.** Prediction DMA khớp epoch Macro-F1 tốt nhất 17/24/16; mã trainer đang có chọn balanced accuracy tốt nhất ở epoch 9/3/16. Cần revision mã hoặc log gốc để giải thích seed 42 và 123.
3. **Bảng 7 và Hình 6 chỉ là phân tích thăm dò trên validation** tại specificity 90% và 95%, theo lựa chọn của tác giả. Ngưỡng được chọn và đánh giá trên cùng validation; chưa có calibration/test độc lập. Không diễn giải các điểm này là hiệu năng triển khai lâm sàng.
4. Phải phân biệt **đầy đủ file phân tích** với **đủ bằng chứng tái lập toàn bộ quá trình huấn luyện**. Gói đạt điều thứ nhất; các giới hạn ở UNRESOLVED_PROVENANCE.md vẫn còn.

## SHA-256 của ba manifest

| Seed | SHA-256 |
|---|---|
| 42 | `852398c82955b14707dd212ddb9f49751c4e649cbcf9a23d666ebef0aee8342e` |
| 123 | `1f769f014afa43183e7fcc251b9652c9e2aa0ef08ff20514bff92a762e21bb3e` |
| 2026 | `075ece13b75649d207f269a3000b07c61809ccc05593dd1d71a14797704bc6f1` |

## Chạy kiểm tra hoặc phân tích lại

```bash
python -m pip install -r requirements.txt
python code/verify_integrity.py
python code/test_analysis.py
bash code/run_all.sh
```

run_all.sh chỉ tái tính phân tích và hình từ prediction có sẵn, không train lại. Mã train.py/model.py là alias của các file nguồn thực tế; toàn bộ module gốc vẫn được giữ kèm.
