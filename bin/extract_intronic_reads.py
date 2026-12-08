#!/usr/bin/env python3
"""
Intronic fragments and the positions of their 3' ends.

Each fragment is represented by one point: the most 3' aligned base over both mates, in the
direction of transcription (soft-clipped bases excluded). On the + strand that is the
largest aligned position, on the - strand the smallest. It says that the RNA molecule reached at
least that far, whatever the library protocol. In dUTP libraries it is the 5' end of read 1, which
is where the first-strand cDNA was primed.

A fragment is intronic when its point lies in a kept intron at least --junction_padding bp from
both of its ends. The padding keeps out exonic fragments whose alignment hangs a few bp past an
annotated splice junction. Every fragment therefore belongs to at most one intron. The points are
taken over the whole (untrimmed) intron, so the intron trimming is applied downstream and can change
without another pass over the BAM.

Writes the intronic fragments (intronic_reads_sorted.bam), which are removed from the FASTQ files
before Salmon, so that exon and intron counts are disjoint, and the number of points at each
position, per strand (intronic_points_{plus,minus}_strand.bedGraph, 0-based end-exclusive, sorted,
positions without points left out).

For paired-end data, a pair is used only if both mates pass the filters, since one mate alone gives
only a lower bound on the point. Reads are not deduplicated.
"""

import argparse
import bisect
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple, Optional, Iterator

import pandas as pd
import pysam
from tqdm import tqdm


class StrandednessType(StrEnum):
    FORWARD = 'forward'
    REVERSE = 'reverse'


class Alignment(NamedTuple):
    chromosome: str
    strand: str
    read_1: pysam.AlignedSegment
    read_2: Optional[pysam.AlignedSegment] = None


class Intron(NamedTuple):
    name: str
    chromosome: str
    strand: str
    start: int
    end: int


class ChromAndStrand(NamedTuple):
    chromosome: str
    strand: str


def get_point(alignment: Alignment) -> int:
    """0-based position of the fragment's most 3' aligned base, in the direction of transcription."""
    blocks = alignment.read_1.get_blocks()
    if alignment.read_2 is not None:
        blocks = blocks + alignment.read_2.get_blocks()
    if alignment.strand == '+':
        return max(block_end for _, block_end in blocks) - 1
    elif alignment.strand == '-':
        return min(block_start for block_start, _ in blocks)
    else:
        raise ValueError(f"Strand must be '+' or '-', got {alignment.strand!r}.")


def write_bedgraph(points: dict[str, Counter], output_file: Path) -> None:
    """One line per position with at least one point, sorted by chromosome name and position."""
    with open(output_file, 'w') as file:
        for chromosome in sorted(points):
            for position, count in sorted(points[chromosome].items()):
                file.write(f'{chromosome}\t{position}\t{position + 1}\t{count}\n')


def ignore_read(read: pysam.AlignedSegment, mapq_threshold=255) -> bool:
    return (read.mapping_quality < mapq_threshold or
            read.is_secondary or
            read.is_supplementary or
            read.is_unmapped)


def generate_alignments(bam_input: pysam.AlignmentFile,
                        paired: bool,
                        strandendess_type: StrandednessType,
                        mapq_threshold: int = 255) -> Iterator[Alignment]:
    if not paired:
        for read in tqdm(bam_input, mininterval=1):
            if ignore_read(read, mapq_threshold=mapq_threshold):
                continue
            if strandendess_type == StrandednessType.FORWARD:
                strand = '+' if read.is_forward else '-'
            elif strandendess_type == StrandednessType.REVERSE:
                # SE reverse-stranded: the single read is antisense to the transcript,
                # so transcript strand is opposite to the read mapping strand.
                strand = '+' if read.is_reverse else '-'
            else:
                raise RuntimeError(f'Invalid strandedness {strandendess_type}')
            yield Alignment(chromosome=read.reference_name, strand=strand, read_1=read)
        return

    reads_1: dict[str, pysam.AlignedSegment] = {}
    reads_2: dict[str, pysam.AlignedSegment] = {}

    for read in tqdm(bam_input, mininterval=1):
        if ignore_read(read, mapq_threshold=mapq_threshold):
            continue

        if read.is_read1 and read.query_name not in reads_2:
            reads_1[read.query_name] = read
            continue
        elif read.is_read2 and read.query_name not in reads_1:
            reads_2[read.query_name] = read
            continue

        if read.is_read1 and read.query_name in reads_2:
            read_1 = read
            read_2 = reads_2.pop(read.query_name)
        elif read.is_read2 and read.query_name in reads_1:
            read_1 = reads_1.pop(read.query_name)
            read_2 = read
        else:
            raise ValueError('Inconsistent detection of paired reads!')

        if read_1.reference_name != read_2.reference_name:
            raise ValueError('Paired reads aligned to different chromosomes!')

        if strandendess_type == StrandednessType.FORWARD:
            strand = '+' if read_1.is_forward else '-'
        elif strandendess_type == StrandednessType.REVERSE:
            strand = '+' if read_2.is_forward else '-'
        else:
            raise RuntimeError(f'Invalid strandendess {strandendess_type}')

        yield Alignment(chromosome=read_1.reference_name,
                        strand=strand,
                        read_1=read_1,
                        read_2=read_2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_bam',
                        type=Path,
                        required=True,
                        help='Path to the input .bam file.')
    parser.add_argument('--introns_tsv',
                        type=Path,
                        required=True,
                        help='Path to the introns.tsv file written by extract_genomic_features_from_gtf.R.')
    parser.add_argument('--output_folder',
                        type=Path,
                        default='.')
    parser.add_argument('--strandedness',
                        type=StrandednessType,
                        choices=[StrandednessType.FORWARD, StrandednessType.REVERSE],
                        default=StrandednessType.REVERSE,
                        help="Either 'forward' or 'reverse'."
                        )
    parser.add_argument('--junction_padding',
                        type=int,
                        required=True,
                        help="Smallest distance in bp of a fragment's point from both ends of the intron "
                             "for the fragment to be intronic.")
    parser.add_argument('--mapq_threshold',
                        type=int,
                        help='Min. MAPQ value used to filter reads in the .bam file. '
                             'The default value of 255 corresponds to uniquely mapped reads by STAR. '
                             'Please note that different alignment tools may use different values of MAPQ '
                             'for uniquely mapped reads, e.g. HISAT2 assigns MAPQ of 60 to them.',
                        default=255)
    parser.add_argument('--unpaired_sequencing', action='store_false', dest='paired_sequencing',
                        help='Use for unpaired sequencing (paired sequencing is assumed otherwise).')

    args = parser.parse_args()

    output_folder: Path = args.output_folder
    junction_padding = args.junction_padding
    if junction_padding < 0:
        raise ValueError('--junction_padding must be non-negative.')

    output_folder.mkdir(exist_ok=True, parents=True)

    introns_df = pd.read_csv(args.introns_tsv,
                             sep='\t',
                             dtype={"chromosome": "string", "strand": "string"})

    introns_by_chrom_and_strand: dict[ChromAndStrand, list[Intron]] = defaultdict(list)
    for name, chromosome, strand, start, end in zip(introns_df['intron_id'],
                                                    introns_df['chromosome'],
                                                    introns_df['strand'],
                                                    introns_df['start'],
                                                    introns_df['end']):
        padded_start = start + junction_padding
        padded_end = end - junction_padding
        if padded_end <= padded_start:
            continue
        introns_by_chrom_and_strand[ChromAndStrand(chromosome=chromosome, strand=strand)].append(
            Intron(name=name, chromosome=chromosome, strand=strand, start=padded_start, end=padded_end))
    introns_by_chrom_and_strand = {key: sorted(value, key=lambda x: x.start) for
                                   key, value in introns_by_chrom_and_strand.items()}

    # A point is looked up in the one intron starting at or before it, which needs the introns of
    # each strand to be disjoint.
    for intron_list in introns_by_chrom_and_strand.values():
        for intron_1, intron_2 in zip(intron_list, intron_list[1:]):
            if intron_1.end > intron_2.start:
                raise ValueError(
                    f"Overlapping introns detected:\n"
                    f"{intron_1.name=}, {intron_1.start=}, {intron_1.end=} \n"
                    f"{intron_2.name=}, {intron_2.start=}, {intron_2.end=} \n"
                    f"Please provide a table of non-overlapping introns."
                )

    intron_starts_by_chrom_and_strand = {key: [intron.start for intron in value] for
                                         key, value in introns_by_chrom_and_strand.items()}
    intron_ends_by_chrom_and_strand = {key: [intron.end for intron in value] for
                                       key, value in introns_by_chrom_and_strand.items()}

    output_unsorted_bam_path = output_folder / 'intronic_reads_unsorted.bam'
    output_sorted_bam_path = output_folder / 'intronic_reads_sorted.bam'

    points_by_strand: dict[str, dict[str, Counter]] = {'+': defaultdict(Counter),
                                                       '-': defaultdict(Counter)}

    bam_input = pysam.AlignmentFile(Path(args.input_bam), "rb")
    bam_output = pysam.AlignmentFile(output_unsorted_bam_path, "wb", template=bam_input)

    for alignment in generate_alignments(bam_input=bam_input,
                                         paired=args.paired_sequencing,
                                         strandendess_type=args.strandedness,
                                         mapq_threshold=args.mapq_threshold):
        chrom_and_strand = ChromAndStrand(alignment.chromosome, alignment.strand)
        intron_starts = intron_starts_by_chrom_and_strand.get(chrom_and_strand)
        if not intron_starts:
            continue  # for a case that no introns are present on given contig, e.g. for MtDNA
        point = get_point(alignment)

        intron_index = bisect.bisect_right(intron_starts, point) - 1
        if intron_index < 0 or point >= intron_ends_by_chrom_and_strand[chrom_and_strand][intron_index]:
            continue

        points_by_strand[alignment.strand][alignment.chromosome][point] += 1
        bam_output.write(alignment.read_1)
        if alignment.read_2 is not None:
            bam_output.write(alignment.read_2)

    bam_input.close()
    bam_output.close()
    pysam.sort("-o", str(output_sorted_bam_path), str(output_unsorted_bam_path), catch_stdout=False)
    pysam.index(str(output_sorted_bam_path))
    output_unsorted_bam_path.unlink()

    write_bedgraph(points_by_strand['+'], output_folder / 'intronic_points_plus_strand.bedGraph')
    write_bedgraph(points_by_strand['-'], output_folder / 'intronic_points_minus_strand.bedGraph')
