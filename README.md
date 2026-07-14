# Butterfly Image Classification — Fast EfficientNetB2

Dự án phân loại ảnh bướm sử dụng **Transfer Learning** với mô hình **EfficientNetB2** trên TensorFlow/Keras.

Notebook được tối ưu theo hướng chạy nhanh hơn trên Kaggle bằng cách giảm kích thước ảnh, tăng batch size, sử dụng mixed precision và fine-tuning một phần mô hình.

## 1. Mục tiêu

Xây dựng mô hình có khả năng nhận diện và phân loại các loài bướm dựa trên hình ảnh.

Quy trình chính gồm:

- Đọc và kiểm tra dữ liệu.
- Mã hóa nhãn bằng `LabelEncoder`.
- Chia dữ liệu thành tập huấn luyện và tập validation.
- Tăng cường dữ liệu bằng Albumentations.
- Cân bằng lớp bằng class weight.
- Huấn luyện classification head.
- Fine-tuning một phần EfficientNetB2.
- Đánh giá mô hình trên tập validation.
- Lưu mô hình và tạo file submission nếu có tập test.

## 2. Mô hình và cấu hình

| Thành phần | Cấu hình |
|---|---|
| Backbone | EfficientNetB2 |
| Pretrained weights | ImageNet |
| Kích thước ảnh | 260 × 260 |
| Batch size | 32 |
| Head training | 3 epochs |
| Fine-tuning | Tối đa 20 epochs |
| Tỷ lệ layer fine-tune | Khoảng 20% layer cuối |
| Optimizer | AdamW |
| Loss function | Categorical Crossentropy |
| Label smoothing | 0.05 |
| Mixed precision | Có |
| Data augmentation | Albumentations |
| MixUp | Có |
| CutMix | Có |
| Early stopping | Có |

Số epoch thực tế có thể thấp hơn do `EarlyStopping`.

## 3. Cấu trúc dữ liệu

Notebook mặc định sử dụng dataset Kaggle:

```text
/kaggle/input/ai-1904-dpl-302-m-butterfly-image-classification/
├── Training_set.csv
├── train/
│   └── train/
│       ├── image_1.jpg
│       ├── image_2.jpg
│       └── ...
├── Testing_set.csv
└── test/
    └── test/
        ├── image_1.jpg
        ├── image_2.jpg
        └── ...
```

File `Training_set.csv` cần có hai cột:

```text
filename,label
image_1.jpg,MONARCH
image_2.jpg,COMMON ROSE
```

File test cần có cột:

```text
filename
image_1.jpg
image_2.jpg
```

## 4. File chính

```text
Butterfly_Classification_Fast_EfficientNetB2.ipynb
```

Notebook đã bao gồm toàn bộ quy trình từ đọc dữ liệu đến huấn luyện, đánh giá và tạo submission.

## 5. Thư viện sử dụng

Các thư viện chính:

```text
tensorflow
keras
albumentations
opencv-python
numpy
pandas
matplotlib
scikit-learn
```

Kaggle thường đã cài sẵn các thư viện cần thiết. Trong trường hợp thiếu Albumentations, có thể chạy:

```python
!pip install -q albumentations
```

## 6. Cách chạy trên Kaggle

### Bước 1: Tạo notebook

Tạo một notebook mới trên Kaggle hoặc upload file:

```text
Butterfly_Classification_Fast_EfficientNetB2.ipynb
```

### Bước 2: Thêm dataset

Chọn:

```text
Add Input
```

Sau đó thêm dataset:

```text
ai-1904-dpl-302-m-butterfly-image-classification
```

### Bước 3: Bật GPU

Vào:

```text
Settings → Accelerator → GPU
```

### Bước 4: Chạy notebook

Chọn:

```text
Run All
```

Notebook sẽ tự động:

1. Kiểm tra đường dẫn dữ liệu.
2. Đọc và chia tập train/validation.
3. Tạo data generator.
4. Huấn luyện classification head.
5. Fine-tuning EfficientNetB2.
6. Đánh giá mô hình.
7. Lưu model và kết quả.

## 7. Data augmentation

Pipeline augmentation bao gồm:

- Random Resized Crop.
- Horizontal Flip.
- Vertical Flip.
- Affine Transformation.
- Hue/Saturation Adjustment.
- Brightness/Contrast Adjustment.
- Coarse Dropout.
- MixUp.
- CutMix.

Notebook không sử dụng `A.Normalize()` vì EfficientNet của Keras đã có lớp rescaling bên trong và nhận ảnh ở khoảng giá trị từ `0` đến `255`.

## 8. Quy trình huấn luyện

### Giai đoạn 1: Train classification head

Toàn bộ EfficientNetB2 được đóng băng.

Chỉ các layer phía trên được huấn luyện:

- Global Average Pooling.
- Batch Normalization.
- Dropout.
- Dense Softmax.

Learning rate:

```text
1e-3
```

### Giai đoạn 2: Fine-tuning

Khoảng 20% layer cuối của EfficientNetB2 được mở khóa.

Các layer Batch Normalization vẫn được giữ ở trạng thái đóng băng để quá trình fine-tuning ổn định hơn.

Learning rate:

```text
2e-5
```

## 9. File đầu ra

Sau khi chạy xong, các file được lưu trong:

```text
/kaggle/working/
```

Các file chính gồm:

```text
best_head.keras
best_model.keras
final_model.keras
class_names.json
training_history.csv
history_head.csv
history_fine_tune.csv
submission.csv
```

### Ý nghĩa

- `best_head.keras`: model tốt nhất ở giai đoạn train classification head.
- `best_model.keras`: model tốt nhất trong giai đoạn fine-tuning.
- `final_model.keras`: model ở trạng thái cuối cùng.
- `class_names.json`: danh sách tên các lớp.
- `training_history.csv`: lịch sử huấn luyện tổng hợp.
- `submission.csv`: kết quả dự đoán tập test.

Nên ưu tiên sử dụng:

```text
best_model.keras
```

vì đây là model có `val_accuracy` cao nhất trong giai đoạn fine-tuning.

## 10. Chỉ số đánh giá

Notebook theo dõi các chỉ số:

- Training accuracy.
- Validation accuracy.
- Top-5 accuracy.
- Training loss.
- Validation loss.
- Classification report.

Model tốt nhất được lựa chọn dựa trên:

```text
val_accuracy
```

## 11. Cách tải model đã huấn luyện

Sau khi notebook chạy xong:

1. Mở tab `Output`.
2. Chọn file cần tải.
3. Tải `best_model.keras`, `class_names.json` và `submission.csv`.

## 12. Xử lý lỗi thường gặp

### Lỗi thiếu bộ nhớ GPU

Thông báo thường gặp:

```text
ResourceExhaustedError
CUDA out of memory
```

Cách khắc phục:

```python
BATCH_SIZE = 16
```

Nếu vẫn lỗi:

```python
BATCH_SIZE = 8
```

### Không tìm thấy file CSV

Kiểm tra lại:

```python
TRAIN_CSV_PATH
```

Đường dẫn mặc định:

```text
/kaggle/input/ai-1904-dpl-302-m-butterfly-image-classification/Training_set.csv
```

### Không tìm thấy ảnh

Kiểm tra thư mục:

```python
TRAIN_DIR
```

Đường dẫn mặc định:

```text
/kaggle/input/ai-1904-dpl-302-m-butterfly-image-classification/train/train
```

### Validation accuracy dao động

Có thể giảm mức augmentation:

```python
MIXUP_PROB = 0.15
CUTMIX_PROB = 0.15
```

Hoặc giảm learning rate fine-tuning:

```python
learning_rate = 1e-5
```

### Thời gian chạy vẫn lâu

Có thể sử dụng cấu hình nhẹ hơn:

```python
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
FINE_TUNE_EPOCHS = 15
```

Hoặc thay EfficientNetB2 bằng EfficientNetB0.

## 13. Khuyến nghị

- Bật GPU trước khi chạy.
- Không nên sử dụng augmentation màu quá mạnh vì màu sắc và hoa văn cánh là đặc trưng quan trọng để phân biệt loài bướm.
- Theo dõi `val_accuracy` và `val_loss` để phát hiện overfitting.
- Sử dụng `best_model.keras` thay vì model ở epoch cuối.
- Có thể dùng Test Time Augmentation hoặc ensemble để cải thiện kết quả nếu cần độ chính xác cao hơn.

## 14. Tác giả

Notebook được xây dựng cho bài toán phân loại ảnh bướm bằng Deep Learning và Transfer Learning trên Kaggle.
