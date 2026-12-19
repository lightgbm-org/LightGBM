# Security

## Reporting Security Issues

> [!WARNING]
> Do not report security vulnerabilities through public GitHub issues!

Instead, please open a private vulnerability report in this repository, on the "Security and quality" tab.

See https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately

## Report Details

We prefer all communications to be in English.

Reports should include the following:

* reproducible example showing how the vulnerability can be exploited (including which inputs the attack must control)
* statement about the impact (including affected versions)

And we'd appreciate if they also include:

* statement about whether you are interested in implementing the fix yourself

## Disclosure Policy

This project is staffed exclusively by volunteers.
Please be patient and allow us time to respond before disclosing vulnerabilities.

We prefer to coordinate disclosure privately, and are committed to giving credit for confirmed vulnerabilities.

## Security Model

Only issues that occur when LightGBM is used in ways this section describes as safe are treated as vulnerabilities.

Issues that require an attacker to control a trusted input are bugs, and should be reported publicly.

## Supported Versions

Security patches are only made in the newest release.

The project does not maintain long-term support branches or backport fixes.

### Binary Data Formats

Binary `Dataset` files (`.bin`) are considered trusted inputs.
I/O issues related to the handling of these files should be treated as normal bugs and reported publicly.
Do not process untrusted LightGBM `.bin` files.

The Python package supports the `pickle` serialization format, and data in that format are considered trusted inputs.
The security risks related to `pickle` are well known and well-documented, including in the Python standard library's documentation (https://docs.python.org/3/library/pickle.html).

The R package supports R's built-in `RDS` and `.RData` serialization formats ([docs](https://stat.ethz.ch/R-manual/R-devel/library/base/html/readRDS.html)), and data in those formats are considered trusted inputs.
Do not process untrusted `.rds` files.

### Model Files

LightGBM-custom model text files (e.g. `.json` and `.txt`) are considered untrusted inputs.

Comprehensively validating these model files is not practical for the project.
Issues that could cause serious problems (such as memory safety problems that could lead to arbitrary code execution) are considered vulnerabilities and should be reported privately.
Other issues that merely cause program crashes or resource exhaustion can be reported publicly as normal bugs.

Load and run untrusted models in an isolated environment.

### Training Data

Training data are considered trusted inputs.
Issues like resource exhaustion, segmentation faults, etc. triggered by particular training data contents should be reported publicly as normal bugs.
Do not process untrusted training data.

LightGBM may log or record in model files details like feature names, file names, and raw data values (such as the values of categorical features) that could contain sensitive information.
These are necessary for the correct functioning of the library.
Remove sensitive information from training data or ensure that LightGBM's logs and output artifacts are stored securely and protected from unauthorized access.

### Data used for prediction

Data passed to `predict()` are considered untrusted inputs.
This includes in-memory data (e.g. NumPy arrays or R matrices) and data files.

### Network

LightGBM supports distributed training, in which multiple processes communicate over a network to coordinate model training.
All participants in such networks (indicated by parameters like `machine_list` or `machines`) are trusted.

Communication between machines in distributed training is done without encryption or authentication.
Only run distributed training in an isolated network.
