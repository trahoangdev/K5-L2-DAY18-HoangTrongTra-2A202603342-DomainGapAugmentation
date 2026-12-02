# Báo cáo Day 18

Mã số: 2A202603342
Link fork GitHub: https://github.com/trahoangdev/K5-L2-DAY18-HoangTrongTra-2A202603342-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, cấu hình GPU T4 x2. Lệnh lab dùng CUDA:0, một Tesla T4 14.912 MiB. Python 3.13.16, torch 2.11.0+cu130, ultralytics 8.4.214. Các lượt dùng seed 0, protocol 2, imgsz 480 và freeze 10.

## 1. Dữ liệu và rà nhãn

Dữ liệu gồm 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh CARLA để chọn cho train và 24 ảnh CARLA để đo gap. Ảnh gốc có kích thước 480×300. Nhãn thật được rà trực quan với hỗ trợ AI, xem ảnh tổng thể rồi phóng to vùng khó. Các quyết định dưới đây phản ánh lượt rà có hỗ trợ AI và cần được người học kiểm lại trước khi nộp. Lệnh labels xuất hai ảnh tổng hợp để đối chiếu với XML.

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa | car sau rà | person sau rà |
|---|---:|---:|---:|---:|---:|---:|
| test_real | 121 | 4 | 2 | 18 | 106 | 21 |
| real_train | 143 | 1 | 2 | 33 | 136 | 10 |

Lỗi rõ nhất là nắp capo của xe gắn camera bị gán thành car, ví dụ r045.jpg, r047.jpg và r019.jpg. Các box này được xóa. Ở r011.jpg, hai người đi xe đạp bên phải được loại khỏi person, còn người áo trắng đi bộ ở bên trái nhóm được bổ sung. Ở r058.jpg, bổ sung hai người đi bộ qua đường và chỉnh box phần người nhìn thấy dưới biển che. Ở r028.jpg, sửa hai box ô tô đang ôm lẫn xe liền kề và loại box trùng. Hai người đứng ở mé trái của r028.jpg và người đang đi bộ qua đường vẫn được giữ.

Trường hợp khó là người đứng cạnh xe đạp so với người đang điều khiển xe, cùng các ô tô chỉ lộ một phần sau người hoặc bụi cây. Quy tắc được áp dụng theo tư thế nhìn thấy, box ôm phần hiện ra. Xe buýt và người đang đi xe được bỏ qua. Ngưỡng kích thước trong công cụ là diện tích 144 pixel², vì vậy một người hẹp hơn 12 pixel vẫn có thể được giữ khi đủ diện tích và nhận dạng được. Số giữ, chỉnh, thêm, xóa là thống kê ghép box tự động của labels, nên một sửa đổi dịch box nhiều có thể được tính thành thêm và xóa.

Bằng chứng gồm [XML test](results/test_labels.xml), [XML train](results/train_labels.xml), [ảnh soát test](results/test_labels.jpg) và [ảnh soát train](results/train_labels.jpg). Bộ nhãn được chốt trước baseline với hash e2852487ac18. Tập test_real được giữ riêng để đánh giá, ảnh tham chiếu phong cách chỉ lấy từ real_train.

## 2. Baseline và domain gap

Hai baseline dùng cùng bộ nhãn đã chốt, seed 0, protocol 2, iterations 400, imgsz 480 và freeze 10. real_only dùng 30 ảnh thật, synth_only dùng đủ 448 ảnh simulator. Hai lượt tắt augmentation. Thời gian train trong lượt chạy lại được ghi lần lượt là 103 và 58 giây, chưa gồm toàn bộ thời gian dự đoán và tải tài nguyên. AP50 dưới đây lấy từ scorer của lab.

Domain gap (điểm AP50): 64.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 37.4 | 58.1 | 16.6 | 58.2 |
| synth_only | 31.4 | 38.7 | 24.0 | 95.5 |

Gap được tính bằng 95.5 − 31.4 = 64.1 điểm AP50. synth_only có recall thật 26.0% và precision 78.6% tại confidence 0.25, chỉ tìm được 33/127 vật chuẩn tại ngưỡng này. real_only có recall 51.2% và precision 71.4%. Synthetic giúp baseline nhận ra person tốt hơn trên AP50, nhưng AP50 car trên ảnh thật giảm 19.4 điểm so với real_only, kéo AP50 chung xuống 6.0 điểm.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), r028.jpg có nhiều ô tô đỗ bên phải và các vật nhỏ bên trái bị đánh dấu đỏ. r011.jpg chỉ có chiếc xe trắng phía trước được tìm thấy trong khi xe tải, xe xa và người đi bộ bị bỏ sót. Đây là mô tả ảnh dự đoán thực tế. Ảnh thật có bóng cây, vật thể dày đặc và che nhau, còn nhiều ảnh CARLA có người đứng tách khỏi nền, kích thước lớn và góc nhìn lặp lại. Khác biệt này là giả thuyết giải thích gap, bằng chứng hiện có chưa tách riêng tác động của từng yếu tố.

[Batch real_only](results/real_only_batch.jpg) cho thấy ảnh thật và box sau letterbox, ví dụ hai person nhỏ ở r051.jpg. [Batch synth_only](results/synth_only_batch.jpg) có người nổi rõ trong cảnh đêm, sương và nền đường ít vật hơn. Xe buýt trong ảnh simulator được giữ làm nền theo quy tắc lớp của bài.

## 3. Quá trình thử nghiệm

Các lượt bổ sung giữ real 1, seed 0, iterations 400, imgsz 480, freeze 10 và cùng hash nhãn. Cấu hình được lưu trước khi chạy. Mỗi kết quả được đối chiếu với lượt trước để quyết định bước tiếp theo. Bốn lượt lần lượt thay lượng synthetic, thử lật ngang rồi quay về mốc mix100 để thử pipeline FDA offline sau khi lật ngang giảm AP50.

Bộ lọc min_car 1 giữ 231/448 ảnh CARLA, loại 217 ảnh có n_car bằng 0 theo metadata. Bộ lọc này ưu tiên bổ sung ví dụ car trong khi person đã xuất hiện trong mọi ảnh synthetic. Danh sách được lấy theo hash seed 0. mix100 là tập con của mix200 khi giữ nguyên bộ lọc, giảm thay đổi do chọn nhóm ảnh khác. Đã xem mẫu ảnh có box từ đầu, giữa và cuối danh sách, gồm cảnh sáng, đêm và sương. mix200 có 101 ảnh đêm, 89 ảnh mưa, 57 ảnh sương và tổng 238 car, 208 person. mix100 có 48 ảnh đêm, 45 ảnh mưa, 26 ảnh sương và tổng 117 car, 103 person. Những cảnh có xe buýt vẫn có thể được giữ nếu có car khác đủ điều kiện. Không dùng danh sách loại thủ công.

| Lượt | Giả thuyết và thay đổi | AP50 thật | car | person | AP50 synth | Quyết định |
|---|---|---:|---:|---:|---:|---|
| mix200 | Thêm 200 ảnh có car vào 30 ảnh thật để tăng đa dạng | 48.9 | 69.9 | 27.8 | 99.8 | Tăng 11.5 điểm so với real_only. Thử giảm lượng synthetic để tăng tỷ lệ ảnh thật |
| mix100 | Giảm synthetic còn 100, giữ bộ lọc và seed | 48.1 | 62.0 | 34.2 | 99.8 | Giảm 0.8 điểm chung nhưng person tăng 6.4 điểm. Dùng làm mốc để thử lật ngang |
| mix100_flip | Thêm fliplr 0.5 so với mix100 | 45.9 | 66.1 | 25.7 | 99.8 | Giảm 2.2 điểm so với mix100, loại lật ngang khỏi lượt nâng cao |
| mix100_fda | Quay về mix100, thêm một bản sao FDA cho mỗi synthetic | 48.4 | 61.0 | 35.8 | 99.8 | Tăng 0.3 điểm so với mix100, vẫn thấp hơn mix200 0.5 điểm. Chọn mix200 theo AP50 chung |

Trong [batch mix200](results/mix200_batch.jpg), ví dụ train-s-03-0015.jpg có xe buýt làm nền cùng car và person, các box vẫn đặt lên hai lớp cần học. [Batch mix100](results/mix100_batch.jpg) có cả ảnh thật r059.jpg, r046.jpg và ảnh simulator, vật thể vẫn nhận ra được sau letterbox. Batch đầu của mix200 chỉ tình cờ hiển thị synthetic, tỷ lệ đầy đủ được kiểm bằng manifest của cả lượt. [Ảnh misses mix100](results/mix100_misses.jpg) cho thấy tìm được nhiều xe gần hơn ở r028.jpg so với synth_only, nhưng người và xe nhỏ ở xa vẫn bị bỏ sót.

[Batch lật ngang](results/mix100_flip_batch.jpg) cho thấy r046.jpg được đảo trái-phải so với batch mix100 và box car dịch theo đúng ảnh, xe và người vẫn nhận ra được. Dù phép biến đổi giữ tính hợp lệ của box, AP50 person giảm 8.5 điểm. Tại confidence 0.25, số person tìm đúng tăng từ 6 lên 7 nhưng false positive tăng từ 6 lên 11, nên recall cao hơn chưa kéo AP lên. Kết quả này dẫn đến quyết định bỏ fliplr ở lượt FDA.

[Ảnh trước và sau FDA](results/mix100_fda_augmented.jpg) có gốc bên trái, biến đổi bên phải. Vị trí và hình dạng vật thể được giữ, nhưng ảnh đêm xuất hiện mảng sáng xanh, vùng tối tím và quầng màu rõ. [Batch FDA](results/mix100_fda_batch.jpg) vẫn có box car và person bám vật thể, ví dụ m084_c1.jpg và train-s-03-0015_c1.jpg. Ảnh sau FDA có nhiều màu giả, vì vậy tăng AP50 0.3 điểm trên tập nhỏ chưa đủ để kết luận cách này đã làm phong cách gần ảnh thật hơn.

FDA lấy ảnh tham chiếu từ real_train. Việc thêm bản sao đồng thời làm đổi số lượt ảnh và tỷ lệ ảnh thật trong manifest, vì vậy so sánh cuối chỉ đo tác động của cả pipeline FDA cộng bản sao. Muốn tách riêng tác dụng đổi phong cách cần thêm đối chứng bản sao với cùng số ảnh và không FDA.

## 4. Kết quả và kết luận

Notebook đã được chạy lại từ đầu sau khi chuẩn hóa URL repo thành K5-L2-DAY18-HoangTrongTra-2A202603342-DomainGapAugmentation. Cả 11 ô mã đều thực thi thành công. Sáu lượt chạy lại khớp toàn bộ metric, cấu hình và hash nhãn e2852487ac18 với bản trước. Đây là bằng chứng tái lập trong cùng môi trường và seed 0.

Bảng dưới lấy trực tiếp từ python scripts/lab.py compare sau khi hoàn tất hai baseline và bốn lượt thử. AP50, recall và precision trên thang 0–100. Cột Bước ghi iterations trong cấu hình, tổng batch thực tế được làm tròn theo epoch.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 37.4 | 58.1 | 16.6 | 51.2 | 71.4 | 58.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.4 | 38.7 | 24.0 | 26.0 | 78.6 | 95.5 |
| mix200 | 30+200+0 | 400 | 480 | 10 | 48.9 | 69.9 | 27.8 | 52.8 | 78.8 | 99.8 |
| mix100_fda | 30+100+100 | 400 | 480 | 10 | 48.4 | 61.0 | 35.8 | 52.0 | 70.2 | 99.8 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 48.1 | 62.0 | 34.2 | 52.8 | 73.6 | 99.8 |
| mix100_flip | 30+100+0 | 400 | 480 | 10 | 45.9 | 66.1 | 25.7 | 54.3 | 69.7 | 99.8 |

Cấu hình được chọn là **mix200**, lưu tại [experiments/mix200.json](experiments/mix200.json). Lượt này dùng 30 ảnh thật và 200 ảnh CARLA đã lọc min_car 1, seed 0, iterations 400, imgsz 480, freeze 10, augmentation tắt. AP50 thật là **48.9**, tăng **11.5 điểm AP50** so với real_only 37.4. AP50 car tăng 11.8 điểm và person tăng 11.2 điểm. Precision tăng từ 71.4% lên 78.8%, recall tăng từ 51.2% lên 52.8% tại confidence 0.25. Bằng chứng gồm [manifest](datasets/mix200/train.txt), [record](results/mix200.json), [batch](results/mix200_batch.jpg) và [ảnh misses](results/mix200_misses.jpg).

mix100_fda có AP50 person cao nhất trong sáu lượt, đạt 35.8, nhưng AP50 chung thấp hơn mix200 0.5 điểm. Tiêu chí chọn đã được đặt là AP50 chung trên test_real, nên chọn mix200. Lật ngang giảm điểm và FDA chỉ tăng nhẹ so với mốc mix100, trong phạm vi thử hiện tại việc chọn và trộn synthetic đóng góp rõ hơn hai augmentation đã thử.

Giới hạn lớn là dùng chung 24 ảnh thật để so nhiều cấu hình và chỉ chạy một seed. Tập này có 21 person, nên một vật được tìm thêm đã làm recall person thay đổi khoảng 4.8 điểm phần trăm. Chênh lệch 0.5–0.8 điểm AP50 giữa các lượt gần nhau có thể do mẫu và huấn luyện. Số iterations cũng được quy đổi lên epoch nguyên, lần lượt 400 batch ở real_only, 448 ở synth_only, 406 ở mix200 và mix100_fda, 408 ở mix100 và mix100_flip. FDA còn thay cả số ảnh và tỷ lệ miền trong manifest. Những điều này giới hạn suy luận nguyên nhân và độ ổn định của thứ hạng.

Kết quả 48.9 và mức tăng 11.5 điểm chỉ áp dụng cho 24 ảnh test_real đã rà. Phần 5 điểm trên tập chấm riêng cần Coach xác nhận và chạy đánh giá riêng, hiện chưa có số liệu của tập đó. Nhãn có hỗ trợ AI và các quyết định khó cần người học kiểm lại trước khi nộp. Thư viện điều khiển lab, hai baseline và nhãn simulator được giữ theo bản lớp, scripts/augment.py dùng nguyên bản cho các phép biến đổi đã có.
