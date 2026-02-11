# 電気図 OCR 抽出

## Build
```bash
docker compose build
```

## Run
```bash
docker compose run --rm ocr python extract_columns_ocr.py --image /data/page0.png
```

必要に応じて PDF 入力も可能です。

```bash
docker compose run --rm ocr python extract_columns_ocr.py --pdf /data/電気図1.pdf
```

出力ファイルは `/data` 以下に生成されます（例: `/data/output.csv`, `/data/output.xlsx`, `/data/debug/...`）。

## Validate Against Ground Truth
```bash
docker compose run --rm ocr python validate_against_gt.py \
  --ocr /data/output.csv \
  --gt "/data/機器表と電力制御盤表.xlsx のコピー.xlsx - 電力制御盤４列のみ.csv" \
  --out /data/validation_report.csv \
  --set-diff-out /data/set_diff.csv \
  --coverage-out /data/coverage_report.txt \
  --coverage-csv-out /data/coverage_complete.csv
```

出力物:
- `/data/validation_report.csv`: 行対応ベースの検証結果（差分分析用）
- `/data/set_diff.csv`: 正規化後の機器番号集合差分（`gt_only`/`ocr_only`）
- `/data/coverage_report.txt`: 一致率と行数差要因をまとめたテキストレポート
- `/data/coverage_complete.csv`: GT準拠で機器番号+kWを網羅した監査付き完成CSV

`docker-compose.yml` は `DATA_DIR` を使って入力データのホスト側パスを切り替え可能です。  
未指定時は `./data` が `/data` にマウントされます。

`/mnt/data` を使う場合:
```bash
DATA_DIR=/mnt/data docker compose run --rm ocr python extract_columns_ocr.py --image /data/page0.png
```
