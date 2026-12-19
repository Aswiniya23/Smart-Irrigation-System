import pandas as pd

data = pd.read_csv("dataset/weatherAUS.csv")

data["Date"] = pd.to_datetime(data["Date"])

# Paper preprocessing
data = data.dropna()

# Sort by location and date
data = data.sort_values(
    by=["Location", "Date"]
).reset_index(drop=True)

# Find continuous date segments
all_segments = []

for location, group in data.groupby("Location"):

    group = group.sort_values("Date").copy()

    # Identify date gaps
    date_diff = group["Date"].diff().dt.days

    # Start a new segment whenever date gap occurs
    group["Segment"] = (date_diff > 1).cumsum()

    for segment_id, segment in group.groupby("Segment"):

        all_segments.append({
            "Location": location,
            "Segment": segment_id,
            "Days": len(segment)
        })

segments_df = pd.DataFrame(all_segments)

print("\nCONTINUOUS SEQUENCE ANALYSIS")
print("--------------------------------")

print("Total Continuous Segments:", len(segments_df))

print("\nSegment Length Summary:")
print(segments_df["Days"].describe())

print("\nSegments with at least 3 days:",
      (segments_df["Days"] >= 3).sum())

print("Segments with at least 7 days:",
      (segments_df["Days"] >= 7).sum())

print("Segments with at least 10 days:",
      (segments_df["Days"] >= 10).sum())

print("Segments with at least 30 days:",
      (segments_df["Days"] >= 30).sum())

print("\nTotal Records in Continuous Segments:",
      segments_df["Days"].sum())

print("\nLSTM SEQUENCE ANALYSIS COMPLETED!")