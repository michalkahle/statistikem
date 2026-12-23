# intersystems-irispython: DATE values read from an index come back as raw $H strings

Findings from 18 Dec 2026, collected for a bug report to InterSystems. Diagnostic cells
are at the end of `da/mkah/Poledne/CABG/CABG_data.ipynb` (cells 27–44); they contain
real patient IDs, so do not attach that notebook to the report.

## Status

- **Fixed in `intersystems-irispython` 5.4.3** (per the user, 23 Dec 2026). No report to
  InterSystems needed.
- statistikem `read_sql()` / `execute_sql()` take `driver='native'` (default, requires
  >= 5.4.3 and refuses 5.4.2) or `driver='jdbc'`.
- Still to do: rerun the probes with 5.4.3 to confirm on our server; regenerate vycuc
  document caches written between 23 Nov and the upgrade.

## Environment

| | |
|---|---|
| Native driver | `intersystems-irispython` 5.4.2 (`iris.dbapi`) |
| JDBC driver (works correctly) | `intersystems-jdbc-3.8.4.jar` via JayDeBeApi 1.2.3 / JPype 1.5.2, OpenJDK 17 |
| Python | 3.11.2, Linux (Debian, kernel 6.1) |
| IRIS server | unknown – get it with `SELECT $ZVERSION` |

## Symptom

A `%Date` column (`EntryDate` in `Zlatokop_Docs.DataHAMS`) is reported in
`cursor.description` with type code **1091** in every query, but its value arrives either
as `datetime.date` or as a **string** such as `'58142'`, the logical `$H` value
(days since 1840-12-31; 58142 = 2000-03-09). With 5.4.3 the same queries return
`datetime.date` values identical to the converted raw values. Which one depends on the query plan, not on the
SQL text or the column.

## Results

`probe` = `cursor.execute(sql)`, then the Python type of `EntryDate` across all rows.
`<pid>` is a patient with 3 rows, `<id>` one of its row IDs.

| # | Query | Python type |
|---|---|---|
| 1 | `SELECT ID, EntryDate, Patient->DateOfBirth AS DOB FROM Zlatokop_Docs.DataHAMS WHERE ID = <id>` | `date` (both columns) |
| 2 | `SELECT ID, EntryDate FROM … WHERE ID = <id> ORDER BY EntryDate` | `date` |
| 3 | `SELECT ID, EntryDate, Content FROM … WHERE ID = <id>` | `date` |
| 4 | `SELECT Content, EntryDate FROM … WHERE ID = <id>` | `date` |
| 5 | `SELECT ID, EntryDate FROM … WHERE ID = <id> AND Status BETWEEN 50 AND 89` | `date` |
| 6 | `SELECT ID, EntryDate FROM … WHERE ID = <id> AND Content IS NOT NULL` | `date` |
| 7 | `SELECT TypeHAMS, EntryDate FROM … WHERE ID = <id>` | `date` |
| 8 | `SELECT ID, EntryDate FROM … WHERE Patient = <pid>` | **`str` ×3** |
| 9 | `SELECT ID, EntryDate, Content FROM … WHERE Patient = <pid>` | `date` ×3 |
| 10 | `SELECT ID, EntryDate, Content FROM … WHERE Patient = <pid> ORDER BY EntryDate` | **`str` ×3** |
| 11 | `SELECT Content, TypeHAMS, EntryDate FROM … WHERE Status BETWEEN 50 AND 89 AND Patient = <pid> AND Content IS NOT NULL ORDER BY EntryDate` | **`str` ×3** |
| 12 | same as 11 with `Content` last | **`str` ×3** |

Ruled out: column order (4, 12), a text/stream column before the date (4, 7), the
`Status` and `IS NOT NULL` filters (5, 6), number of rows by itself (9).

`EXPLAIN` of 8 and 9 (identical apart from `Content`):

- **8 → `str`**: `Read index map Zlatokop_Docs.DataHAMS.PATSTDT2, using the given Patient,
  and looping on Status, EntryDate, and ID.` – nothing else; the master map is never read.
- **9 → `date`**: `Read index map Zlatokop_Docs.DataHAMS.PAT2, using the given Patient, and
  looping on ID.` then `Read master map Zlatokop_Docs.DataHAMS.IDKEY, using the given idkey
  value.`

## Conclusion

When the value of a DATE column is taken from an **index subscript** (covering index,
query 8) or most likely from an **index used for ordering** (queries 10–12, `PATSTDT2` is
ordered by `EntryDate`), the native driver returns the logical `$H` value as `str`. When it
is read from the master map, it returns `datetime.date`. The declared type (1091) is the
same in both cases, so the driver has the information it needs to convert.

Hypothesis (not verified): the server sends the subscript value typed as a string and the
master-map value typed as an integer, and the driver converts only integers for DATE
columns. JDBC 3.8.4 returns correct dates for the same queries (all caches written before
the switch to the native driver on 23 Nov 2026 have proper dates).

## Impact seen

- vycuc document headers since 23 Nov 2026 show `# 58157 …` in place of the date:
  1339/1339 files in Poledne/CABG, 2158/2177 in Zahradka/CKD-screening-Tx (outpatient query
  with `GROUP BY … HAVING EntryDate = MAX(EntryDate)`, i.e. also a temp-file/index path).
  Those caches must be regenerated; the CKD extraction ran without report dates.
- `pd.read_sql_query(..., parse_dates=[...])` on such a column gets `'58142'`, which fails
  to parse or parses wrongly.

## Next steps for the report

1. `SELECT $ZVERSION` for the server version.
2. Self-contained repro on a test namespace, no patient data, e.g.
   ```sql
   CREATE TABLE Test.DateIdx (Grp INTEGER, D DATE, Txt VARCHAR(100));
   CREATE INDEX GrpD ON Test.DateIdx (Grp, D);
   INSERT INTO Test.DateIdx VALUES (1, '2000-03-14', 'a');
   INSERT INTO Test.DateIdx VALUES (1, '2000-03-24', 'b');
   -- expected str with the native driver (covering index):
   SELECT D FROM Test.DateIdx WHERE Grp = 1;
   -- expected date (master map needed for Txt):
   SELECT D, Txt FROM Test.DateIdx WHERE Grp = 1;
   ```
   Run both with `iris.dbapi` and with JDBC, print `type(value)` and `cursor.description`.
3. Check TIME and TIMESTAMP columns the same way (TIME would arrive as seconds after
   midnight, TIMESTAMP as `'58142,3600'`), and whether newer `intersystems-irispython`
   versions fix it.
4. Report to InterSystems (WRC or the driver's GitHub issues) with the repro, versions and
   the two `EXPLAIN` plans above.
