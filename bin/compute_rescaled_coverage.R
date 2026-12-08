#!/usr/bin/env Rscript

# Intron counts and binned coverage of one sample, from the fragments' 3' points
# (extract_intronic_reads.py) inside the trimmed introns (compute_intron_trimming.py).
#
# The intronic read count of an intron is the number of fragments whose point lies in its trimmed
# region. The region is split into --num_bins bins of equal length, numbered from the 5' end, which
# need not fall on base boundaries. The points at a base are shared among the bins that base
# overlaps, in proportion to the overlap: with fewer bases than bins a base is spread over several
# bins, otherwise only a base that straddles a bin boundary is split, between two. The bins
# therefore sum to the intron's intronic read count.
#
# Writes <basename>.parquet (column intron_id and one column per bin) and
# <basename>.intron_read_counts.tsv (columns intron_id and count).

library(argparse)
library(GenomicRanges)
library(readr)
library(tibble)
library(arrow)


parser <- ArgumentParser()

parser$add_argument("--bed_graph_plus",
                    required = TRUE,
                    help = "A .bedGraph.gz file with the number of points at each position, plus strand.")
parser$add_argument("--bed_graph_minus",
                    required = TRUE,
                    help = "A .bedGraph.gz file with the number of points at each position, minus strand.")
parser$add_argument("--introns_trimmed_tsv",
                    required = TRUE,
                    help = "The introns_trimmed.tsv file written by compute_intron_trimming.py.")
parser$add_argument("--output_file_basename",
                    required = TRUE,
                    help = "Base name of the output files (without the extension).")
parser$add_argument("--output_folder", help = "Folder to which the result will be saved.",
                    default = '.')
parser$add_argument("--num_bins",
                    default = 100,
                    type = "integer",
                    help = "Number of bins into which the coverage will be rescaled.")

args <- parser$parse_args()
num_bins <- args$num_bins

introns <- read_tsv(args$introns_trimmed_tsv,
                    col_types = cols(chromosome = col_character(), strand = col_character()),
                    show_col_types = FALSE)
if (!all(introns$strand %in% c("+", "-"))) {
  stop("Every intron needs strand + or -.")
}

# The bedGraph is 0-based end-exclusive with one position per line; GRanges are 1-based.
read_points <- function(bed_graph_file, strand) {
  points_df <- read_tsv(bed_graph_file,
                        col_names = c("chromosome", "start", "end", "count"),
                        col_types = "cddd")
  if (any(points_df$end - points_df$start != 1)) {
    stop("Expected one position per line in ", bed_graph_file, ".")
  }
  GRanges(points_df$chromosome,
          IRanges(points_df$start + 1, width = 1),
          strand = rep(strand, nrow(points_df)),
          count = points_df$count)
}

points <- c(read_points(args$bed_graph_plus, "+"), read_points(args$bed_graph_minus, "-"))
trimmed_introns <- GRanges(introns$chromosome,
                           IRanges(introns$start_trimmed + 1, introns$end_trimmed),
                           strand = introns$strand)

hits <- findOverlaps(points, trimmed_introns, ignore.strand = FALSE)
if (anyDuplicated(queryHits(hits)) > 0) {
  stop("Some points lie in more than one trimmed intron; the introns of a strand must be disjoint.")
}
intron_index <- subjectHits(hits)
point_counts <- points$count[queryHits(hits)]
position <- start(points)[queryHits(hits)]
length_trimmed <- introns$length_trimmed[intron_index]

# Distance in bp from the 5' end of the trimmed region, 0 to length_trimmed - 1.
offset <- ifelse(introns$strand[intron_index] == "+",
                 position - (introns$start_trimmed[intron_index] + 1),
                 introns$end_trimmed[intron_index] - position)

# In units of 1 / num_bins bp, base `offset` spans [offset * num_bins, (offset + 1) * num_bins) and
# bin b (0-based) spans [b * L, (b + 1) * L), with L the trimmed length. Working in these units
# keeps every boundary an integer, so the shares are exact. The base overlaps bins first_bin to
# last_bin.
base_start <- offset * num_bins
base_end <- (offset + 1) * num_bins
first_bin <- base_start %/% length_trimmed
last_bin <- (base_end - 1) %/% length_trimmed
num_bins_spanned <- last_bin - first_bin + 1

point_row <- rep(seq_along(offset), num_bins_spanned)
bin <- first_bin[point_row] + sequence(num_bins_spanned) - 1
overlap <- pmin(base_end[point_row], (bin + 1) * length_trimmed[point_row]) -
  pmax(base_start[point_row], bin * length_trimmed[point_row])
share <- point_counts[point_row] * overlap / num_bins

coverage <- matrix(0, nrow = nrow(introns), ncol = num_bins)
cell_sums <- tapply(share, as.integer(intron_index[point_row] + nrow(introns) * bin), sum)
coverage[as.integer(names(cell_sums))] <- cell_sums
intron_counts <- as.vector(tapply(point_counts, factor(intron_index, levels = seq_len(nrow(introns))),
                                  sum, default = 0))

colnames(coverage) <- sprintf("coverage_bin_%03d", seq_len(num_bins))
coverage_df <- as_tibble(coverage) |>
  add_column(intron_id = introns$intron_id, .before = 1)
write_parquet(coverage_df,
              file.path(args$output_folder, paste0(args$output_file_basename, ".parquet")))
write_tsv(tibble(intron_id = introns$intron_id, count = intron_counts),
          file.path(args$output_folder, paste0(args$output_file_basename, ".intron_read_counts.tsv")))
