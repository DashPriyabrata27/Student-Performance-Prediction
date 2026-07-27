"""
===============================================================================
File Name   : utils.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
Common utility functions used across the project.

===============================================================================
"""

import matplotlib.pyplot as plt
import pandas as pd


def print_section(title: str) -> None:
    """
    Print a formatted section heading.
    """

    print("\n" + "=" * 80)
    print(title.upper())
    print("=" * 80)


def save_figure(
    file_name: str,
    directory,
    dpi: int,
) -> None:
    """
    Save matplotlib figure.
    """

    plt.tight_layout()

    plt.savefig(
        directory / file_name,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close()


def save_dataframe(
    df: pd.DataFrame,
    output_path,
) -> None:
    """
    Save a DataFrame as CSV.
    """

    df.to_csv(
        output_path,
        index=False,
    )

    print(f"\nSaved : {output_path}")