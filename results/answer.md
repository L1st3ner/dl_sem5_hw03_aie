# Анализ confusion matrix (задание 4.2)

На тестовой выборке accuracy около 93,4 %. Больше всего ошибок в нескольких конкретных парах классов, остальные классы модель почти не путает.

Пары, которые путаются чаще всего: Highway и River (Highway -> River: 24, River -> Highway: 26; всего: 50); Herbaceous Vegetation и Permanent Crop (PermanentCrop -> Herbaceous: 18, Herbaceous -> PermanentCrop: 7; всего: 25); River и Pasture (River -> Pasture: 19, Pasture -> River: 3; всего: 22); River и SeaLake (SeaLake -> River: 13, River -> SeaLake: 7; всего: 20); Forest и Herbaceous Vegetation (Forest -> Herbaceous: 11, Herbaceous -> Forest: 7; всего: 18); AnnualCrop и PermanentCrop (PermanentCrop -> AnnualCrop: 11, AnnualCrop -> PermanentCrop: 7; всего: 18)

Почему эти классы могут быть похожи (мои предположения):
- **Highway и River:** и дорога, и река на снимке выглядят как узкая протяжённая полоса, пересекающая местность; снимки EuroSAT небольшие, поэтому мелких деталей почти нет и остаются в основном форма и цвет, а они у этих двух классов близки; ещё на таких снимках вокруг реки или дороги часто видны поля и растительность, что сбивает модель; возможно, поэтому река иногда принимается и за Pasture
- **Herbaceous Vegetation и Permanent Crop:** оба класса - растительность разного типа, и на RGB-снимке с таким разрешением это просто зелёная текстура без чётких границ
- **Forest и Herbaceous Vegetation, AnnualCrop и PermanentCrop:** это зелёные участки, которые различаются в основном оттенком и мелкой текстурой, и на RGB-снимках без дополнительных спектральных каналов эта разница небольшая
- **SeaLake, Pasture и River:** cкорее всего, дело в тёмных оттенках: тёмная вода по цвету может быть похожа и на растительность, и на реку
