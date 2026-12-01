"""One-click VS Code driver for the full May–September SOFR history."""
from full_history_driver import run
from full_history_excel_export import export_all


def main():
    run()
    export_all()
    print("Full-history CSV, JSON, state, and Excel outputs written to full_history_outputs/")

if __name__ == "__main__":
    main()
