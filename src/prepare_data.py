from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_FOLDER = REPO_ROOT / "data"

laps_df = pd.read_parquet(DATA_FOLDER / "laps_2023_2025.parquet")
race_control_df = pd.read_parquet(DATA_FOLDER / "race_control_2023_2025.parquet")

cleaning_log = [("raw rows", len(laps_df))]


def drop_rows(table, rows_to_remove, reason):
    """Remove the rows where rows_to_remove is True and record how many went."""
    cleaning_log.append((reason, -int(rows_to_remove.sum())))
    return table[~rows_to_remove].copy()


# 1. fix types 
laps_df["date_start"] = pd.to_datetime(laps_df["date_start"], format="ISO8601", utc=True)
laps_df["race_date"] = pd.to_datetime(laps_df["race_date"], format="ISO8601", utc=True)

# 2. flags that must be computed BEFORE any row is removed
driver_in_race = ["session_key", "driver_number"]
last_lap_of_stint = laps_df.groupby(driver_in_race + ["stint_number"])["lap_number"].transform("max")
last_stint_of_driver = laps_df.groupby(driver_in_race)["stint_number"].transform("max")
laps_df["is_in_lap"] = (laps_df["lap_number"] == last_lap_of_stint) & (laps_df["stint_number"] < last_stint_of_driver)

laps_df["race_laps"] = laps_df.groupby("session_key")["lap_number"].transform("max")
laps_df["laps_remaining"] = laps_df["race_laps"] - laps_df["lap_number"]


# 3. neutralised laps (safety car, virtual safety car, red flag) 
def find_neutralised_laps(race_control_table):
    neutralised_lap_pairs = []   # list of (session_key, lap_number)

    safety_car_messages = (race_control_table[race_control_table["category"] == "SafetyCar"]
                           .dropna(subset=["lap_number"])
                           .sort_values("date"))

    for race_session_key, race_messages in safety_car_messages.groupby("session_key"):
        period_start_lap = None   # lap where the current safety car period began
        for message_row in race_messages.itertuples():
            message_text = str(message_row.message).upper()
            message_lap = int(message_row.lap_number)

            if "DEPLOYED" in message_text:
                if period_start_lap is not None:   # previous period never got an end message
                    neutralised_lap_pairs += [(race_session_key, lap_in_period)
                                              for lap_in_period in range(period_start_lap, message_lap + 1)]
                period_start_lap = message_lap
            elif ("IN THIS LAP" in message_text or "ENDING" in message_text) and period_start_lap is not None:
                neutralised_lap_pairs += [(race_session_key, lap_in_period)
                                          for lap_in_period in range(period_start_lap, message_lap + 1)]
                period_start_lap = None

        if period_start_lap is not None:           # still open at the end of the data
            neutralised_lap_pairs += [(race_session_key, lap_in_period)
                                      for lap_in_period in range(period_start_lap, period_start_lap + 4)]  # assume about 3 laps

    red_flag_messages = race_control_table[race_control_table["flag"] == "RED"].dropna(subset=["lap_number"])
    for red_flag_row in red_flag_messages.itertuples():
        neutralised_lap_pairs += [(red_flag_row.session_key, int(red_flag_row.lap_number)),
                                  (red_flag_row.session_key, int(red_flag_row.lap_number) + 1)]

    neutralised_table = pd.DataFrame(neutralised_lap_pairs,
                                     columns=["session_key", "lap_number"]).drop_duplicates()
    neutralised_table["neutralised"] = True
    return neutralised_table


laps_df = laps_df.merge(find_neutralised_laps(race_control_df),
                        on=["session_key", "lap_number"], how="left")
laps_df["neutralised"] = laps_df["neutralised"].fillna(False).astype(bool)

# 4. remove laps that do not show normal tyre wear 
laps_df = drop_rows(laps_df, laps_df["lap_number"] == 1, "lap 1 (standing start)")
laps_df = drop_rows(laps_df, laps_df["is_pit_out_lap"], "pit out-laps")
laps_df = drop_rows(laps_df, laps_df["is_in_lap"], "pit in-laps")
laps_df = drop_rows(laps_df, laps_df["neutralised"], "safety car / VSC / red flag laps")

# 5. missing values
laps_df = drop_rows(laps_df, laps_df["lap_duration"].isna(), "missing lap time")
laps_df = drop_rows(laps_df, laps_df["compound"].isna() | laps_df["tyre_age"].isna(), "missing tyre info")
laps_df = drop_rows(laps_df, ~laps_df["compound"].isin(["SOFT", "MEDIUM", "HARD"]),
                    "not a dry compound (INTERMEDIATE, WET, UNKNOWN)")

# 6. remaining very slow laps (107% of the driver's median in that race)
driver_median_lap_time = laps_df.groupby(["session_key", "driver_number"])["lap_duration"].transform("median")
laps_df = drop_rows(laps_df, laps_df["lap_duration"] > 1.07 * driver_median_lap_time,
                    "laps slower than 107% of driver median")

# 7. types, split, column selection
laps_df["stint_number"] = laps_df["stint_number"].astype(int)
laps_df["tyre_age"] = laps_df["tyre_age"].astype(int)
laps_df["split"] = np.where(laps_df["year"] <= 2024, "train", "test")

columns_to_keep = ["session_key", "year", "circuit", "meeting_name", "driver_number",
                   "name_acronym", "team_name", "lap_number", "race_laps", "laps_remaining",
                   "stint_number", "compound", "tyre_age", "lap_duration", "split"]
clean_laps_df = laps_df[columns_to_keep].reset_index(drop=True)
clean_laps_df.to_parquet(DATA_FOLDER / "laps_clean.parquet")

cleaning_log.append(("clean rows", len(clean_laps_df)))
cleaning_log_df = pd.DataFrame(cleaning_log, columns=["step", "rows"])
cleaning_log_df.to_csv(DATA_FOLDER / "cleaning_log.csv", index=False)
print(cleaning_log_df.to_string(index=False))
print(clean_laps_df.shape)
print(clean_laps_df["split"].value_counts())