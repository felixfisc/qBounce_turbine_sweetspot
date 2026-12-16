# The Python code used for data handling was developed with assistance from OpenAI's ChatGPT (GPT-6, December 2026).
from pathlib import Path

FILE_PATH = Path("tof_helper_functions\shared_values.txt")

def write_t_open_ms(t_open_ms, t_open_ms_err):
    values = {}

    # Read existing values to preserve them
    if FILE_PATH.exists():
        with open(FILE_PATH, "r") as f:
            for line in f:
                if "=" in line:
                    key, value = line.strip().split("=", 1)
                    values[key.strip()] = value.strip()

    # Update values
    values["t_open_ms"] = str(t_open_ms)
    values["t_open_ms_err"] = str(t_open_ms_err)

    # Write everything back
    with open(FILE_PATH, "w") as f:
        for key, value in values.items():
            f.write(f"{key} = {value}\n")

def write_delta_t(delta_t, delta_t_err):
    values = {}

    # Read existing values to preserve them
    if FILE_PATH.exists():
        with open(FILE_PATH, "r") as f:
            for line in f:
                if "=" in line:
                    key, value = line.strip().split("=", 1)
                    values[key.strip()] = value.strip()

    # Update values
    values["delta_t"] = str(delta_t)
    values["delta_t_err"] = str(delta_t_err)

    # Write everything back
    with open(FILE_PATH, "w") as f:
        for key, value in values.items():
            f.write(f"{key} = {value}\n")


def read_t_open_ms():
    values = {}

    with open(FILE_PATH, "r") as f:
        for line in f:
            if "=" in line:
                key, value = line.strip().split("=", 1)
                values[key.strip()] = float(value.strip())

    return values["t_open_ms"], values["t_open_ms_err"]

def read_delta_t():
    values = {}

    with open(FILE_PATH, "r") as f:
        for line in f:
            if "=" in line:
                key, value = line.strip().split("=", 1)
                values[key.strip()] = float(value.strip())

    return values["delta_t"], values["delta_t_err"]