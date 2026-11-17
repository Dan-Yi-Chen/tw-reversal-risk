## 改了什麼、為什麼

<!-- 一兩句話。「為什麼」比「改了什麼」重要 —— 改了什麼看 diff 就知道。 -->

## 影響範圍

- [ ] 資料層 `src/twdata/`(注意:會影響所有人拿到的資料,請特別仔細看)
- [ ] 特徵 `src/twrisk/features/`
- [ ] 模型 `src/twrisk/models/`
- [ ] 文件

## 跑過的檢查

- [ ] `pytest` 全過
- [ ] 在**沒有資料的環境**也跑過一次(`TWDATA_HOME` 指到空資料夾,見 CONTRIBUTING.md)
- [ ] 動到資料層的話:`twdata build` 與 `twdata doctor` 沒有新的 FAIL

## 給審查者

<!-- 希望對方特別看哪裡?有沒有不確定的地方? -->
