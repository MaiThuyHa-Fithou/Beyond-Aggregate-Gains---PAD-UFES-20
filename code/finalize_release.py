#!/usr/bin/env python3
"""Update the release inventory/checksums and optionally write a new ZIP."""
import argparse
import zipfile
from analysis_common import *
from verify_integrity import verify

def required_files():
    required=['README.md','LICENSE','requirements.txt','NOTE_D8_retraining.md','checksums.sha256','data/DATA_ACCESS.md']
    required += [f'data/splits/split_manifest_seed{s}.csv' for s in SEEDS]
    required += [f'predictions/{h}_seed{s}.csv' for h in ['D','D8','DMA_diagnosis','DMA_malignancy','DMA_agegroup'] for s in SEEDS]
    required += [f'history/{m}_seed{s}.csv' for m in MODELS for s in SEEDS]
    required += [f'code/{name}' for name in ['train.py','model.py','metadata_fields.yaml','make_splits.py','paired_analysis.py','spec.json','verify_integrity.py','make_figs.py','class_level_tables.py','operating_point.py','run_all.sh']]
    required += [f'results/{name}.csv' for name in ['table4_aggregate','table5_extended','table6_class_level','table7_operating_point','table8_auxiliary_heads','tableA1_per_split_class']]
    required += [f'results/figures/figure{n}.png' for n in range(2,7)]
    return required

def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')

def vietnamese_report(integrity):
    aggregate=pd.read_csv(ROOT/'results/table4_aggregate.csv')
    paired=pd.read_csv(ROOT/'results/table5_extended.csv')
    paired=paired[(paired.scope=='mean_of_three_splits')&(paired.outcome=='Macro-F1')]
    lines=['# Báo cáo hoàn thiện và kiểm tra gói PAD-UFES-20','',
      'Đã bổ sung đủ các đường dẫn trong cây thư mục yêu cầu. Gói phân tích sử dụng prediction đã cung cấp; không huấn luyện lại. Giấy phép mã nguồn: Apache-2.0 theo lựa chọn của tác giả.','',
      '## Kết quả đã xác minh','',
      '- 15 prediction CSV, mỗi file 460 dòng; 9 history, mỗi file 30 epoch; 3 manifest, mỗi file 2.298 dòng.',
      '- Mỗi seed có 1.838 ảnh train và 460 ảnh validation, từ tập 1.373 bệnh nhân; không giao bệnh nhân giữa train và validation trong cùng seed.',
      '- SHA-256 của manifest khớp giữa sáu mô hình trong từng seed. Các seed khác nhau có hash khác nhau, đúng với ba phân hoạch khác nhau.',
      '- Giữ đủ 18 manifest nguồn, các history gốc, nguồn prediction và cả hai bộ D8 trong evidence/.',
      '- Hoàn thành sáu bảng CSV, Hình 2–6 dạng PNG 300 dpi và PDF vector, cùng mã chạy lại phân tích.','',
      '## Chỉ số chẩn đoán tính lại','',
      '| Mô hình | Macro-F1 trung bình ± SD | CI 95% theo cụm bệnh nhân | Macro AUC trung bình |',
      '|---|---:|---:|---:|']
    for row in aggregate.itertuples():
        lines.append(f'| {row.model} | {row.macro_f1_mean:.4f} ± {row.macro_f1_sd:.4f} | {row.macro_f1_ci_low:.4f}–{row.macro_f1_ci_high:.4f} | {row.macro_auc_mean:.4f} |')
    lines += ['', 'SD dùng mẫu số n−1 qua ba seed. CI sử dụng 10.000 bootstrap theo cụm bệnh nhân trong từng split rồi lấy trung bình ba split. Đây là repeated patient-group validation; không phải kết quả trên tập test độc lập. Table 4 trong gói chỉ gồm D/D8/DMA vì không có prediction của các baseline khác.','',
      '## So sánh cặp Macro-F1','',
      '| So sánh | Chênh lệch | CI 95% | p hoán vị | p Holm, ba so sánh thăm dò |',
      '|---|---:|---:|---:|---:|']
    for row in paired.itertuples():
        lines.append(f'| {row.comparison} | {row.estimate:+.4f} | {row.ci_low:+.4f}–{row.ci_high:+.4f} | {row.permutation_p:.4f} | {row.holm_p:.4f} |')
    lines += ['',
      'Phân tích cặp chạy 10.000 bootstrap và 10.000 hoán vị bằng mã đã giao trước đó, giữ nguyên thứ tự RNG. Holm ở đây chỉ áp dụng ba so sánh đã cung cấp và được ghi rõ là thăm dò. Không đủ dữ liệu tái tạo họ 12 kiểm định của bản bài báo trước. Chênh lệch D+M+A−D chưa đạt p Holm <0,05 trong phân tích ba so sánh này.','',
      '## D8 và lịch sử huấn luyện','',
      'Chọn thống nhất bộ D8 từ d8_from_original_checkpoints theo lần xuất được yêu cầu, không chọn bản có AUC cao hơn. Hai bộ D8 có y_pred giống hệt nhau trong cả ba seed; xác suất khác nhau tối đa khoảng 0,0027–0,0041. Các chỉ số dựa vào nhãn và phân tích cặp không đổi giữa hai bộ; AUC/điểm vận hành có thể thay đổi nhẹ. Chưa có checkpoint hoặc audit xuất dự đoán để xác thực độc lập lịch sử train của D8.','',
      'History DMA đã đưa về bảy cột giống D8. train_loss/val_loss của DMA là loss riêng của chẩn đoán, không phải tổng loss đa nhiệm. Dữ liệu 26 cột gốc được giữ nguyên trong evidence/runs/.','',
      '## Các nội dung phải đối chiếu trước khi chốt bài','',
      '1. **Số trường metadata của D thực tế là 9**, được ghi trong sheet Cau_hinh của results.xlsx ở cả ba seed. Cấu hình hiện tại liệt kê 10 trường ứng viên nhưng không chứng minh cả 10 đã được dùng. D8 có 8 trường được ghi nhận. DMA có 8 trường được suy ra từ danh sách D đã lưu và quy tắc loại age; chưa có encoder hoặc log lịch sử xác nhận trực tiếp.',
      '2. **Mã nguồn huấn luyện hiện tại chưa khớp quy tắc chọn checkpoint lịch sử.** Prediction DMA khớp epoch Macro-F1 tốt nhất 17/24/16; mã trainer đang có chọn balanced accuracy tốt nhất ở epoch 9/3/16. Cần revision mã hoặc log gốc để giải thích seed 42 và 123.',
      '3. **Bảng 7 và Hình 6 chỉ là phân tích thăm dò trên validation** tại specificity 90% và 95%, theo lựa chọn của tác giả. Ngưỡng được chọn và đánh giá trên cùng validation; chưa có calibration/test độc lập. Không diễn giải các điểm này là hiệu năng triển khai lâm sàng.',
      '4. Phải phân biệt **đầy đủ file phân tích** với **đủ bằng chứng tái lập toàn bộ quá trình huấn luyện**. Gói đạt điều thứ nhất; các giới hạn ở UNRESOLVED_PROVENANCE.md vẫn còn.','',
      '## SHA-256 của ba manifest','', '| Seed | SHA-256 |','|---|---|']
    lines += [f'| {r["seed"]} | `{r["sha256"]}` |' for r in integrity['split_checks']]
    lines += ['', '## Chạy kiểm tra hoặc phân tích lại','',
      '```bash','python -m pip install -r requirements.txt','python code/verify_integrity.py','python code/test_analysis.py','bash code/run_all.sh','```','',
      'run_all.sh chỉ tái tính phân tích và hình từ prediction có sẵn, không train lại. Mã train.py/model.py là alias của các file nguồn thực tế; toàn bộ module gốc vẫn được giữ kèm.']
    (ROOT/'BAO_CAO_HOAN_THIEN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    report=verify()
    write_json(ROOT/'results/integrity_report.json',report)
    vietnamese_report(report)
    required=required_files()
    missing=[p for p in required if not (ROOT/p).is_file()]
    pd.DataFrame([{'path':p,'status':'MISSING' if p in missing else 'present'} for p in required]).to_csv(ROOT/'CHECKLIST.csv',index=False,encoding='utf-8-sig')
    (ROOT/'MISSING_FILES.txt').write_text('\n'.join(missing)+('\n' if missing else ''),encoding='utf-8')
    write_json(ROOT/'RELEASE_STATUS.json',{
        'requested_files_present':not missing,'missing_file_count':len(missing),
        'predictions':15,'histories':9,'locked_manifests':3,'result_tables':6,'numbered_figures':5,
        'analysis_from_supplied_predictions':'verified',
        'historical_training_reproduction':'not fully authenticated; see UNRESOLVED_PROVENANCE.md',
        'license':'Apache-2.0 for source code; PAD-UFES-20 retains upstream CC BY 4.0 attribution',
        'operating_points':'author-approved exploratory validation at specificity targets 90% and 95%'})
    if missing:raise ValueError('Missing requested files: '+', '.join(missing))
    with (ROOT/'checksums.sha256').open('w',encoding='utf-8',newline='\n') as stream:
        for path in files():
            if path==ROOT/'checksums.sha256':continue
            stream.write(f'{sha256(path)}  {path.relative_to(ROOT).as_posix()}\n')
    if args.archive:
        target=args.archive.expanduser().resolve()
        if target.is_relative_to(ROOT):raise ValueError('Archive must be outside the source directory')
        target.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files():archive.write(path,(Path(ROOT.name)/path.relative_to(ROOT)).as_posix())
        print('ARCHIVE:',target,'SHA-256:',sha256(target))
    print('Requested file tree complete; historical provenance qualifications remain.')

if __name__=='__main__':main()
