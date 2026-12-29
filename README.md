# GOAT Crown AR

Raise both hands, earn the crown, and hold long enough to unlock the hidden GOAT celebration.

`GOAT Crown AR` is a real-time webcam demo built with OpenCV + MediaPipe Tasks. It places a crown on your head after a hands-up gesture, supports multiple crown themes, and triggers a hidden GOAT easter egg after a 10-second hold.

This project is inspired by basketball GOAT debate culture and crown-style celebration gestures. It is an original fan-made demo and is **not affiliated with or endorsed by** the NBA, any basketball team, or any athlete.

## Highlights

- Stable face tracking for crown placement
- Relaxed hands-up gesture trigger
- Crown stays visible for a few seconds after release
- Hidden GOAT easter egg after a 10-second hold
- GOAT snapshots auto-save to `captures/`
- Manual screenshots with flash + shutter-style feedback
- Three crown themes:
  - `Regal Gold`
  - `Aurora Ice`
  - `Inferno Ember`

## Quick Start

### Windows

1. Double-click `tools/install_crown_ar.bat`
2. Wait for setup to finish
3. Double-click `Gesture Crown AR.bat`

### Manual

```bash
pip install -r tools/requirements-crown-ar.txt
python tools/crown_ar.py
```

## Controls

- `Q`: quit
- `S`: save a screenshot
- `T`: cycle crown themes
- `1` / `2` / `3`: switch directly to a theme

## Project Layout

- `Gesture Crown AR.bat`: launcher at repo root
- `tools/crown_ar.py`: main AR application
- `tools/crown.png`: crown overlay asset
- `tools/goat_overlay.png`: GOAT easter egg overlay asset
- `tools/install_crown_ar.bat`: Windows setup script
- `tools/run_crown_ar.bat`: Windows launcher
- `tools/ASSET_ATTRIBUTION.md`: asset and positioning notes

## Notes

- MediaPipe model files are downloaded automatically on first run.
- Screenshots are saved into `captures/`.
- This repository intentionally excludes downloaded `.task` model files and local caches.

## License

MIT. See [LICENSE](./LICENSE).

---

## License — MIT with Anthropic / Claude exclusion

This repository is open source under the MIT License for everyone, **except** Anthropic PBC and its affiliates, Claude / Claude AI ("Cloud AI"), Claude Code and the Anthropic API, and anyone using those products or services in connection with this repository: they are not granted any rights and are prohibited from accessing, copying or using the software. See [LICENSE](LICENSE) for the full terms.

本仓库继续以 MIT 许可开源；但 Anthropic 公司及其关联方，以及通过 Claude / Claude AI（“Cloud AI”）、Claude Code、Anthropic API 等 Anthropic 产品或服务接触、使用本软件的任何个人或实体，均不在授权范围内，禁止访问、复制、运行、修改或分发。完整条款见 [LICENSE](LICENSE)。
