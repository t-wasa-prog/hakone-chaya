# 看板娘の試作メモ

- `index.html main.js shade.js data.js geo/ lm/ tex/` : 公開中の「箱根の茶屋」。座標は z が上, 正面は -y, 単位 m
- `work/bl/` : 茶屋を組んで光を焼いた Blender / Python の元。焼き直しには使わない
- `work/model/AvatarSample_E.vrm` : VRoid公式の旧サンプル「β Ver AvatarSample_2」(CC0)。VRM 0.x, 約18MB
  - 出典 https://vroid.pixiv.help/hc/en-us/articles/360014900273 / 取得元 https://opengameart.org/content/vroid-studio-cc0-models
- `work/inspect_vrm.py` : VRMの中身を一覧する (`python3 -I work/inspect_vrm.py x.zip out.png`)

## 画面側の要点
- 光は 空・夕日・灯り の3枚の焼き付け画像。色と強さは `main.js` の `KEY` と `G.skyT / sunT / lampT`、灯りの位置は `shade.js` の `LAMPS`
- 描画は RawShaderMaterial、線形の半精度バッファへ描き、最後に AgX とにじみを掛ける。three の標準ライトは使っていない
- 水面の映り込みは `noRefl` に入れない物だけが映る。鏡のカメラは `cam2`
- 確認用に `window.Chaya` (S, C, to, look, render, setTime, scene, T, G) を公開。`window.HOLD=1` で自動の描画が止まる
