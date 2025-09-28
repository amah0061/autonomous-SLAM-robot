import os
import glob
import sys

def delete_files_with_prefix(prefix="targets_manual"):
    """
    Deletes all files in the current working directory whose names
    start with the specified prefix.
    """
    print(f"--- Starting file cleanup for prefix: '{prefix}' ---")

    # Use glob to find all files and directories matching the pattern
    # The '*' is a wildcard matching any characters after the prefix
    search_pattern = f"{prefix}*"
    matching_paths = glob.glob(search_pattern)

    if not matching_paths:
        print(f"No files or directories found starting with '{prefix}' in the current directory.")
        return

    deleted_count = 0
    skipped_count = 0

    print(f"Found {len(matching_paths)} potential matches. Processing...")

    for path in matching_paths:
        # Check if the path is actually a file (to avoid deleting directories)
        if os.path.isfile(path):
            try:
                # Delete the file
                os.remove(path)
                deleted_count += 1
                print(f"  [SUCCESS] Deleted: {path}")
            except OSError as e:
                # Handle permission errors or other OS-level issues
                skipped_count += 1
                print(f"  [ERROR] Could not delete file {path}. Reason: {e.strerror}")
        else:
            # If it's a directory, we skip it
            skipped_count += 1
            print(f"  [SKIP] Skipping directory: {path}")

    print("\n--- Summary ---")
    print(f"Deleted {deleted_count} files.")
    if skipped_count > 0:
        print(f"Skipped {skipped_count} paths (likely directories or permission errors).")
    print("Cleanup process finished.")

if __name__ == "__main__":
    # You can change the prefix here if needed
    delete_files_with_prefix("targets_manual")
