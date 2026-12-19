# Data notes: Paris 2024 Olympic Summer Games

**Source:** Kaggle dataset "Paris 2024 Olympic Summer Games" (https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games).
**Licence:** (paste the licence shown on the Kaggle page here)

Raw CSVs go in `data/raw/` (not committed). The cleaned tables in `data/processed/` are generated with
`python -m src.data.load_data`.

## Raw files

| File | Rows | Used for |
|---|---|---|
| athletes.csv | 11,113 | Athlete profile card, model features |
| medallists.csv | 2,315 | Medal label (one row per athlete per medal) |
| medals.csv | 1,044 | Medal counts and charts (one row per medal, team medal counted once) |
| events.csv | 329 | Events and sports list |
| schedules.csv | 3,895 | Tab 4 Gantt chart |
| venues.csv | 35 | Tab 4 venue map (no coordinates, see known issues) |
| medals_total.csv | 92 | Not used (one bronze short, see known issues) |
| coaches, teams, nocs | | Not used so far |
| schedules_preliminary, technical_officials, torch_route, results/ | | Not used |

## Processed tables

- **athletes.csv:** code, name, gender, country_code, country, continent, height (cm), weight (kg), age,
  discipline, n_disciplines, coach, function, is_competitor, n_medals, best_medal, won_medal, label_unclear
- **medals.csv:** medal, medal_date, name, gender, discipline, event, event_type, code, country_code, country, continent

## Cleaning rules

- Height and weight of 0 mean "unknown" and become missing. Units are cm and kg.
- Age is calculated on the opening day, 2024-07-26.
- `discipline` is the first sport in the athlete's `disciplines` list.
- `is_competitor` = function is "Athlete" and current is true (10,921 athletes; alternates are excluded).
- `won_medal` = 1 if the athlete appears in medallists.csv with `is_medallist` true (2,007 of 10,921, about 18.4%).
- `label_unclear` marks 18 athletes whose only medallist rows have `is_medallist` false. They are left out of the model.
- Continent comes from a country-code mapping; AIN (neutral athletes) and EOR (refugee team) are "Other".
- All medal counts come from `medals.csv`, never from `medallists.csv` (which has one row per athlete).
- Model split: 70 / 15 / 15, stratified on `won_medal`, seed 42 (7,632 / 1,635 / 1,636 athletes).

## Known issues

- **Weight** is known for only about 3% of competitors. It is not used as a model feature.
- **Height** is known for about 46%, and by whole sport: 30 of 45 sports have none, 14 have it for over 90%.
- **No photo column** in the data; the profile card uses initials.
- **venues.csv has no latitude/longitude**, and 18 venue names in schedules.csv do not match it. Coordinates
  are added by hand in a separate file keyed on the schedule venue names.
- **medals.csv vs medals_total.csv:** medals.csv has 329 / 330 / 385 = 1,044 medals, matching the official
  final table. medals_total.csv has 384 bronze (1,043 total). The missing medal is Indonesia's bronze
  (INA has 2 medals there but 3 in medals.csv; officially 2 gold, 1 bronze; the missing one is the women's
  badminton singles bronze). We use medals.csv.
- **47 rows in medallists.csv have `is_medallist` = false** (team events: relays, equestrian teams, team sprint
  and pursuit). Their true label is unclear.
- **Team events:** teammates share the same label, so model scores are likely optimistic.
- **Athletes with several sports:** only the first listed sport is used.