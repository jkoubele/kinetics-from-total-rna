#!/usr/bin/env python3
"""
Trimmed introns: the part of each intron whose read coverage the models use.

Each fragment is represented by the most 3' position it covers, in the direction of transcription.
Near a molecule's end the density of these positions departs from the one along its body, and
intron lariats put two such ends inside every intron:

- At the 5' splice site, where the lariat starts. A fragment of length l starting there has its
  3' position l bp downstream, so the density of 3' positions rises from zero like the CDF of the
  fragment length. Trimming the 5' end by the q-quantile of the fragment length leaves a deficit of
  at most (1 - q) times the lariats' share of the density beyond the trim.
- At the branch point, where the lariat loop ends. The tail between the branch point and the 3'
  splice site is shorter than any fragment, so the density drops there. Branch points lie mostly
  within about 50 bp upstream of the 3' splice site, which is the 3' trim.

The models use the trimmed coordinates in place of the annotated ones. A nascent transcript whose
Pol II is within the 3' trim covers the whole trimmed region, just like unspliced RNA, so the
time Pol II takes to transcribe the 3' trim becomes part of the splicing time.

The fragment length distribution is read from Salmon (aux_info/fld.gz). For single-end samples
Salmon only reports its prior, as their fragment length is not observed, so they do not contribute
to the estimate. If no sample is paired-end, a fixed fallback is used and a warning is written. The
5' trim is the median over the paired-end samples of their q-quantiles. All samples share the same
trims, since the coverage model compares coverage shapes between samples.

Writes introns_trimmed.tsv (the columns of introns.tsv plus start_trimmed, end_trimmed and
length_trimmed, 0-based end-exclusive like start and end; introns with nothing left after trimming
are left out), introns_trimmed.gtf (the trimmed introns for genome browsers), intron_trims.tsv (the
trims applied and where the 5' one came from) and fragment_length_quantiles.tsv (per sample).
"""

import argparse
import gzip
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def read_salmon_fragment_length_distribution(fld_file: Path) -> np.ndarray:
    """
    Fragment length probabilities from Salmon's aux_info/fld.gz, indexed by length in bp.

    The file holds one int32 count per length from 0 to --fldMax, scaled by Salmon to a fixed
    total.
    """
    with gzip.open(fld_file, 'rb') as file:
        counts = np.frombuffer(file.read(), dtype='<i4').astype(float)
    if counts.sum() <= 0:
        raise ValueError(f'Empty fragment length distribution in {fld_file}.')
    return counts / counts.sum()


def get_quantile(probabilities: np.ndarray, quantile: float) -> int:
    """Smallest fragment length whose CDF reaches the quantile."""
    return int(np.searchsorted(np.cumsum(probabilities), quantile))


def write_gtf(introns_df: pd.DataFrame, output_file: Path) -> None:
    """GTF of the trimmed introns. GTF is 1-based end-inclusive, hence the +1 on the starts."""
    attributes = (
            'gene_id "' + introns_df['gene_id'] + '"; '
            + 'intron_id "' + introns_df['intron_id'] + '"; '
            + 'number_in_gene "' + introns_df['number_in_gene'].astype(str) + '"; '
            + 'untrimmed_start "' + (introns_df['start'] + 1).astype(str) + '"; '
            + 'untrimmed_end "' + introns_df['end'].astype(str) + '"; '
            + 'length "' + introns_df['length'].astype(str) + '"; '
            + 'length_trimmed "' + introns_df['length_trimmed'].astype(str) + '";'
    )
    gtf_df = pd.DataFrame({
        'seqname': introns_df['chromosome'],
        'source': 'rna_kinetics',
        'feature': 'trimmed_intron',
        'start': introns_df['start_trimmed'] + 1,
        'end': introns_df['end_trimmed'],
        'score': '.',
        'strand': introns_df['strand'],
        'frame': '.',
        'attribute': attributes,
    })
    gtf_df.to_csv(output_file, sep='\t', header=False, index=False, quoting=3)


def trim_introns(introns_df: pd.DataFrame,
                 five_prime_trim: int,
                 three_prime_trim: int) -> pd.DataFrame:
    """Introns with start/end_trimmed added, keeping only those with at least 1 bp left."""
    is_plus = introns_df['strand'] == '+'
    if not introns_df['strand'].isin(['+', '-']).all():
        raise ValueError('Every intron needs strand + or -.')
    trims_at_start = np.where(is_plus, five_prime_trim, three_prime_trim)
    trims_at_end = np.where(is_plus, three_prime_trim, five_prime_trim)

    trimmed_df = introns_df.copy()
    trimmed_df['start_trimmed'] = trimmed_df['start'] + trims_at_start
    trimmed_df['end_trimmed'] = trimmed_df['end'] - trims_at_end
    trimmed_df['length_trimmed'] = trimmed_df['end_trimmed'] - trimmed_df['start_trimmed']
    return trimmed_df[trimmed_df['length_trimmed'] >= 1].reset_index(drop=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--introns_tsv',
                        type=Path,
                        required=True,
                        help='The introns.tsv file written by extract_genomic_features_from_gtf.R.')
    parser.add_argument('--sample_names',
                        nargs='+',
                        required=True)
    parser.add_argument('--fragment_length_files',
                        type=Path,
                        nargs='+',
                        required=True,
                        help="Salmon's aux_info/fld.gz of each sample, in the order of --sample_names.")
    parser.add_argument('--is_paired',
                        nargs='+',
                        required=True,
                        choices=['true', 'false'],
                        help='Whether each sample is paired-end, in the order of --sample_names.')
    parser.add_argument('--fragment_length_quantile',
                        type=float,
                        required=True,
                        help="Quantile of the fragment length used as the 5' trim.")
    parser.add_argument('--three_prime_trim',
                        type=int,
                        required=True,
                        help="bp trimmed from the 3' end of each intron.")
    parser.add_argument('--single_end_five_prime_trim',
                        type=int,
                        required=True,
                        help="5' trim in bp used when no sample is paired-end.")
    parser.add_argument('--five_prime_trim',
                        type=int,
                        default=None,
                        help="5' trim in bp. Overrides the estimate from the fragment lengths.")
    parser.add_argument('--junction_padding',
                        type=int,
                        required=True,
                        help='The --junction_padding of extract_intronic_reads.py. Both trims must be at '
                             'least this long.')
    parser.add_argument('--output_folder',
                        type=Path,
                        default=Path('.'))
    args = parser.parse_args()

    if not len(args.sample_names) == len(args.fragment_length_files) == len(args.is_paired):
        raise ValueError('--sample_names, --fragment_length_files and --is_paired differ in length.')
    if not 0 < args.fragment_length_quantile < 1:
        raise ValueError('--fragment_length_quantile must lie strictly between 0 and 1.')
    if args.junction_padding < 0:
        raise ValueError('--junction_padding must be non-negative.')

    output_folder: Path = args.output_folder
    output_folder.mkdir(exist_ok=True, parents=True)

    quantile_rows = []
    for sample, fld_file, is_paired in zip(args.sample_names, args.fragment_length_files,
                                           args.is_paired):
        is_paired = is_paired == 'true'
        probabilities = read_salmon_fragment_length_distribution(fld_file)
        lengths = np.arange(len(probabilities))
        quantile_rows.append({
            'sample': sample,
            'is_paired': is_paired,
            'fragment_length_mean': float(lengths @ probabilities) if is_paired else np.nan,
            'fragment_length_quantile': (get_quantile(probabilities, args.fragment_length_quantile)
                                         if is_paired else np.nan),
            'max_fragment_length': len(probabilities) - 1,
        })
    quantiles_df = pd.DataFrame(quantile_rows)
    quantiles_df['fragment_length_quantile'] = quantiles_df['fragment_length_quantile'].astype('Int64')
    quantiles_df.to_csv(output_folder / 'fragment_length_quantiles.tsv', sep='\t', index=False)

    warnings: list[str] = []
    paired_df = quantiles_df[quantiles_df['is_paired']]
    paired_quantiles = paired_df['fragment_length_quantile']
    estimate: Optional[int] = (int(round(paired_quantiles.median()))
                               if len(paired_quantiles) > 0 else None)
    if args.five_prime_trim is not None:
        five_prime_trim = args.five_prime_trim
        source = 'override'
    elif estimate is not None:
        five_prime_trim = estimate
        source = 'paired_end_fragment_lengths'
        if (paired_quantiles >= paired_df['max_fragment_length']).any():
            warnings.append(
                f"The {args.fragment_length_quantile} quantile of the fragment length reaches "
                f"Salmon's largest recorded length in at least one sample, so the 5' intron trim "
                f"of {five_prime_trim} bp may be too short. Salmon's --fldMax sets that length.")
    else:
        five_prime_trim = args.single_end_five_prime_trim
        source = 'single_end_default'
        warnings.append(
            f"No sample is paired-end, so the fragment length is not observed and the 5' intron "
            f"trim is the default of {five_prime_trim} bp. If the fragment length of the library "
            f"is known, set intron_five_prime_trim to its {args.fragment_length_quantile} quantile.")

    # The fragments counted in a trimmed intron have to be among those removed before Salmon, which
    # are the ones at least junction_padding bp inside the intron, or exon and intron counts would
    # share fragments.
    for name, trim in [("5'", five_prime_trim), ("3'", args.three_prime_trim)]:
        if trim < args.junction_padding:
            raise ValueError(f"The {name} intron trim of {trim} bp is shorter than the junction "
                             f"padding of {args.junction_padding} bp.")

    pd.DataFrame([{
        'five_prime_trim': five_prime_trim,
        'three_prime_trim': args.three_prime_trim,
        'five_prime_trim_source': source,
        'fragment_length_quantile': args.fragment_length_quantile,
        'five_prime_trim_estimate': estimate,
    }]).to_csv(output_folder / 'intron_trims.tsv', sep='\t', index=False, na_rep='NA')

    introns_df = pd.read_csv(args.introns_tsv, sep='\t',
                             dtype={'chromosome': 'string', 'strand': 'string'})
    trimmed_df = trim_introns(introns_df, five_prime_trim, args.three_prime_trim)
    trimmed_df.to_csv(output_folder / 'introns_trimmed.tsv', sep='\t', index=False)
    write_gtf(trimmed_df, output_folder / 'introns_trimmed.gtf')

    print(f"5' trim {five_prime_trim} bp ({source}), 3' trim {args.three_prime_trim} bp: "
          f"{len(trimmed_df)} of {len(introns_df)} introns have at least 1 bp left.")

    if warnings:
        (output_folder / 'intron_trimming_warning.txt').write_text('\n'.join(warnings) + '\n')

