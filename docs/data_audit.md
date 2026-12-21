# Data Audit Report — MedalMind

## 1. Overview

This document summarizes the data quality checks performed on the Paris 2024 Olympic datasets for the MedalMind project.

The audit focuses on athletes, medals, country codes, schedules, and venue coordinates. Its purpose is to identify missing values, inconsistencies, join-key limitations, and data preparation requirements.

## 2. Athletes Dataset

**Source:** `athletes.csv`  
**Dimensions:** 11,113 rows × 18 columns.

### Missing values

| Column | Missing values |
|---|---:|
| height | 6,035 |
| weight | 10,797 |
| coach | 2,891 |
| best_medal | 9,100 |
| discipline | 3 |
| Other columns | 0 |

### Findings

- The dataset contains the main athlete profile information: name, gender, country, age, discipline, and competition status.
- There is no athlete image or profile photo URL column.
- Height, weight, and coach information are incomplete and should be treated as optional.
- Missing `best_medal` values are expected for athletes who did not win a medal.
- Three athletes have a missing discipline value.

## 3. Athletes and Medals Join Audit

The athletes dataset uses `code` as its athlete identifier, while the medals dataset also contains a `code` column.

An initial comparison returned no matches because the columns had different data types.

After converting both columns to strings and cleaning their values:

- Common athlete/medal codes: 708.
- Medal codes not found in the athletes table: 284.
- Unique medal codes in the medals dataset: 992.

The unmatched examples include synchronized diving, relay swimming, rugby sevens, and team archery events.

These results indicate that team-event medal codes cannot always be directly matched to individual athlete codes.

**Conclusion:** The athlete-level medal association should use the `medallists.csv` dataset and its `code_athlete` field, as implemented in the data preparation pipeline.

## 4. Country and NOC Audit

The country-code consistency check produced the following results:

- Unique country codes in athletes: 206.
- Unique country codes in the NOC reference dataset: 224.
- Athlete country codes without a matching NOC reference: 0.
- Countries in `medals_total.csv`: 92.

The 114 athlete country codes absent from `medals_total.csv` are expected because this dataset only contains countries that won medals.

**Conclusion:** The athlete country codes are fully covered by the NOC reference dataset.

## 5. Schedule Dataset Audit

**Source:** `schedules.csv`  
**Dimensions:** 3,895 rows × 16 columns.

### Missing values

| Column | Missing values |
|---|---:|
| end_date | 2 |
| event | 2 |
| phase | 2 |
| gender | 2 |
| event_type | 2 |
| venue | 2 |
| venue_code | 2 |
| location_description | 2 |
| location_code | 2 |
| url | 85 |

No missing values were found in `start_date`, `day`, `status`, `discipline`, `discipline_code`, or `event_medal`.

### Additional checks

- The schedule contains 47 discipline labels, including ceremony entries.
- Event dates cover 24 July to 11 August 2024.
- Status values include FINISHED, CANCELLED, and SCHEDULED.
- Cancelled events were preserved in the dataset.
- Two events have missing end dates, corresponding to the ceremonies.
- No invalid date ordering was detected.

### GPS coordinates

The original `venues.csv` dataset did not contain latitude or longitude columns.

A venue lookup was therefore created using official venue information and a mapping between schedule venue names and official venue names.

The resulting file is:

`data/processed/venue_coordinates.csv`

It contains 40 mapped venues and four columns:

- `venue_schedule`
- `venue_official`
- `latitude`
- `longitude`

Quality checks confirmed:

- 40 rows.
- 0 missing values.
- 0 duplicate rows.
- 0 duplicate schedule venue names.
- 0 invalid latitude or longitude values.

The updated schedule data also includes GPS coordinates for 3,894 of the 3,895 rows. The Opening Ceremony has no single fixed GPS point because it follows a route along the Seine.

## 6. Data Preparation Decisions

The audit led to the following decisions:

1. Keep missing athlete height, weight, and coach values rather than inventing information.
2. Preserve non-medallists when applying medal filters to athlete data.
3. Use `code_athlete` from `medallists.csv` for athlete-level medal associations.
4. Keep team-event medal records instead of forcing incorrect individual joins.
5. Use the NOC reference dataset for country-code validation.
6. Preserve cancelled schedule events.
7. Use the venue lookup file to associate schedule venues with geographic coordinates.
8. Treat ceremony locations separately when a single GPS point is not appropriate.

## 7. Conclusion

The audit identified several expected missing values and a limitation in directly joining individual athletes with team-event medals.

The country-code mapping is consistent, and the venue coordinate lookup has passed the performed structural and numerical quality checks.

The resulting datasets and lookup file provide a documented basis for the next stages of the MedalMind project.
