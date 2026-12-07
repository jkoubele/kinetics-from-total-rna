#!/usr/bin/env Rscript

# Genomic features from a GTF: introns and constitutive exons.
#
# We define an intron as a region of a gene that is not exonic in any of the gene's transcripts
# (the gene range minus the union of its exons). This is conservative, so that reads from exons of
# any isoform do not end up in the intron coverage. All introns are numbered 5' to 3' within each
# gene, and then split into kept ones (introns.tsv/.gtf) and blacklisted ones
# (blacklisted_introns.tsv/.gtf, with the reasons in the blacklist_reason column, separated by
# semicolons when several apply):
#
# - overlapping_gene: the intron overlaps another gene on the same strand (listed in the
#   overlapping_gene_id attribute). Typical cases are snoRNAs and miRNAs hosted in the intron,
#   whose stable products pile up reads at one spot, and genes nested in the intron. Its reads
#   could come from either gene, including that gene's exons, so they are neither counted nor
#   removed before Salmon.
# - alternative_tss: the 3' end lies within --tss_blacklist_margin bp upstream of a transcription
#   start site of the same gene. Transcription starting there adds reads at the intron's 3' end.
# - non_canonical_acceptor: the gene has an Ensembl canonical transcript (tag Ensembl_canonical,
#   present in Ensembl and GENCODE GTFs) and none of its introns ends at this intron's 3' end or
#   up to --canonical_acceptor_max_distance bp downstream of it. Such an intron usually ends at
#   an exon of a minor isoform. Most transcripts are spliced at an acceptor further downstream,
#   so the elongation in between would look like unspliced RNA. The default tolerance of 50 bp
#   keeps introns whose 3' end is a minor acceptor just upstream of the canonical one, since
#   transcribing 50 bp takes Pol II only about a second.
#   If the GTF has no Ensembl_canonical tag (older releases, other annotation sources), this
#   filter is skipped and genomic_features_warning.txt is written.
#
# Numbering precedes the split, so a kept intron keeps its name whatever is blacklisted. If the
# annotation does not fit the data well, a custom GTF (for example built from the splice
# junctions observed in the samples) can be used instead.
#
# The TSVs are what the pipeline reads. Their columns are intron_id, gene_id, number_in_gene
# (1 for the most 5' intron), chromosome, start, end, strand and length, with start and end
# 0-based and end-exclusive, as in BED, so that length = end - start. The intron_id is
# <gene_id>_<number_in_gene>, but nothing parses it: the gene and the position are read from
# their own columns. The GTFs carry the same introns for genome browsers.
#
# We define a constitutive exon as a stretch of a gene that is exonic in every one of its
# transcripts (the gene's exons cut into disjoint pieces, keeping the pieces shared by all
# transcripts, at least --min_constitutive_exon_length bp long). They are written to
# constitutive_exons.gtf for inspection only; nothing else in the pipeline reads them.

library(argparse)
library(rtracklayer)
library(GenomicRanges)
library(BiocParallel)
library(readr)

parser <- ArgumentParser()
parser$add_argument("--gtf",
                    type = "character",
                    required = TRUE,
                    help = "Path to the input GTF file.")
parser$add_argument("--threads",
                    type = "integer",
                    default = 4,
                    help = "Number of threads used by BiocParallel.")
parser$add_argument("--output_folder",
                    type = "character",
                    default = '.')
parser$add_argument("--min_constitutive_exon_length",
                    type = "integer",
                    default = 20)
parser$add_argument("--tss_blacklist_margin",
                    type = "integer",
                    default = 50,
                    help = paste("Blacklist an intron if its 3' end lies within this many bp",
                                 "upstream of an alternative transcription start site (first exon",
                                 "of another isoform of the same gene). Such introns carry a",
                                 "spurious 3' coverage spike from alt-promoter Pol II loading.",
                                 "Set to 0 to disable blacklisting."))
parser$add_argument("--no_canonical_acceptor_filter",
                    action = "store_false",
                    dest = "canonical_acceptor_filter",
                    help = paste("Disable blacklisting introns whose 3' end is not an intron 3' end of",
                                 "the gene's Ensembl canonical transcript (tag Ensembl_canonical, set in",
                                 "Ensembl and GENCODE GTFs). Such an intron typically ends at an exon of",
                                 "a minor isoform, so most transcripts are spliced at an acceptor further",
                                 "downstream and the elongation in between shows up as unspliced RNA.",
                                 "Without the tag in the GTF the filter is skipped with a warning."))
parser$add_argument("--canonical_acceptor_max_distance",
                    type = "integer",
                    default = 50,
                    help = paste("Largest distance in bp from an intron's 3' end downstream to an",
                                 "intron 3' end of the canonical transcript for the intron not to be",
                                 "blacklisted as non_canonical_acceptor. Set to 0 to require an exact",
                                 "match."))

args <- parser$parse_args()
if (args$canonical_acceptor_max_distance < 0) {
  stop("--canonical_acceptor_max_distance must be non-negative.")
}

register(SnowParam(workers = args$threads, type = "SOCK", progressbar = FALSE))

output_folder <- args$output_folder
if (!dir.exists(output_folder)) {
  dir.create(output_folder, recursive = TRUE)
}

gtf <- rtracklayer::import(args$gtf)

genes <- gtf[gtf$type == "gene"]
exons <- gtf[gtf$type == "exon"]

genes <- genes[!is.na(genes$gene_id)]
exons <- exons[!is.na(exons$gene_id)]

if (anyDuplicated(genes$gene_id) > 0) {
  stop("Duplicated gene_id entries found in 'gene' features.")
}

# Extract gene IDs
gene_type_column <- if ("gene_biotype" %in% names(mcols(genes))) {
  "gene_biotype"
} else if ("gene_type" %in% names(mcols(genes))) {
  "gene_type"
} else {
  stop("Neither 'gene_biotype' nor 'gene_type' found in GTF attributes.")
}

all_gene_ids <- sort(unique(genes$gene_id))
protein_coding_gene_ids <- sort(unique(genes$gene_id[mcols(genes)[[gene_type_column]] == "protein_coding"]))

readr::write_csv(data.frame(gene_id = all_gene_ids),
                 file.path(output_folder, "all_genes.csv"))
readr::write_csv(data.frame(gene_id = protein_coding_gene_ids),
                 file.path(output_folder, "protein_coding_genes.csv"))

# Different annotations (Ensemble vs. Gencode) use different naming for UTRs
utr_types <- intersect(c("five_prime_utr", "three_prime_utr", "UTR"), unique(gtf$type))

exons_and_utr <- gtf[gtf$type %in% c("exon", utr_types)]
exons_and_utr <- exons_and_utr[!is.na(exons_and_utr$gene_id)]

exons_by_gene <- split(exons, exons$gene_id)
gene_ranges_by_gene <- split(genes, genes$gene_id)
exons_and_utr_by_gene <- split(exons_and_utr, exons_and_utr$gene_id)

# Transcription start sites (5' end of each transcript), used to blacklist introns whose
# 3' boundary abuts an alternative TSS. When a gene has an alternative promoter, the first
# exon of a shorter isoform starts inside the gene body; the setdiff-based intron of the
# longer isoform then ends at that TSS (a non-splice boundary), and alt-promoter Pol II
# loading / 5' heterogeneity piles reads up just upstream of it, producing a spurious 3' spike.
exons_with_transcript <- exons[!is.na(exons$transcript_id)]
transcript_spans <- unlist(range(split(exons_with_transcript, exons_with_transcript$transcript_id)))
tss_points <- resize(transcript_spans, width = 1L, fix = "start")
tss_points$gene_id <- exons_with_transcript$gene_id[
  match(names(tss_points), exons_with_transcript$transcript_id)]

# 3' ends of the introns of each gene's Ensembl canonical transcript. rtracklayer keeps only one
# value of the repeated `tag` attribute, so the tag is read from the GTF text instead.
read_canonical_transcript_ids <- function(gtf_path) {
  ids <- character(0)
  readr::read_lines_chunked(
    gtf_path,
    readr::SideEffectChunkCallback$new(function(lines, pos) {
      lines <- lines[grepl("\ttranscript\t", lines) &
                       grepl('tag "Ensembl_canonical"', lines, fixed = TRUE)]
      ids <<- c(ids, sub('.*transcript_id "([^"]+)".*', "\\1", lines))
    }),
    chunk_size = 100000)
  unique(ids)
}

canonical_acceptors <- NULL
genomic_features_warnings <- character(0)
if (args$canonical_acceptor_filter) {
  canonical_ids <- read_canonical_transcript_ids(args$gtf)
  if (length(canonical_ids) == 0) {
    genomic_features_warnings <- c(genomic_features_warnings, paste(
      "The GTF has no transcripts tagged Ensembl_canonical, so introns whose 3' end is not an",
      "acceptor of the canonical transcript were not blacklisted. Older Ensembl and GENCODE",
      "releases and annotations from other sources lack the tag. Some introns may then end at",
      "an exon of a minor isoform and include elongation past it as apparently unspliced RNA."))
  } else {
    canonical_exons <- exons_with_transcript[exons_with_transcript$transcript_id %in% canonical_ids]
    canonical_exons_by_transcript <- split(canonical_exons, canonical_exons$transcript_id)
    canonical_introns <- unlist(psetdiff(unlist(range(canonical_exons_by_transcript)),
                                         canonical_exons_by_transcript))
    canonical_introns$gene_id <- canonical_exons$gene_id[
      match(names(canonical_introns), canonical_exons$transcript_id)]
    canonical_acceptors <- resize(canonical_introns, width = 1L, fix = "end")
    canonical_genes <- unique(canonical_exons$gene_id)
  }
}

# Extract introns
introns_by_gene <- bplapply(
  names(gene_ranges_by_gene),
  function(gene_id, gene_ranges_by_gene, exons_and_utr_by_gene) {

    gene_range <- range(gene_ranges_by_gene[[gene_id]])
    exons_and_utr_ranges <- exons_and_utr_by_gene[[gene_id]]

    if (is.null(exons_and_utr_ranges) || length(exons_and_utr_ranges) == 0) {
      warning("No exon/UTR for gene ", gene_id)
      return(GRanges())
    }

    exons_and_utr_ranges <- GenomicRanges::reduce(exons_and_utr_ranges, ignore.strand = FALSE)
    GenomicRanges::setdiff(gene_range, exons_and_utr_ranges, ignore.strand = FALSE)
  },
  gene_ranges_by_gene = gene_ranges_by_gene,
  exons_and_utr_by_gene = exons_and_utr_by_gene
)
names(introns_by_gene) <- names(gene_ranges_by_gene)


# Extract constitutive exons
constitutive_exons_by_gene <- bplapply(exons_by_gene, function(gene_exons) {
  if (length(gene_exons) == 0) return(GRanges())

  transcripts_ids <- unique(gene_exons$transcript_id)
  num_transcripts <- length(transcripts_ids)

  atomic_exon_ranges <- disjoin(gene_exons, with.revmap = TRUE, ignore.strand = FALSE)

  atomic_exon_to_transcripts <- mcols(atomic_exon_ranges)$revmap

  keep_mask <- vapply(atomic_exon_to_transcripts, function(exon_transcript_indices) {
    length(unique(gene_exons$transcript_id[exon_transcript_indices])) == num_transcripts
  }, logical(1))
  atomic_exon_ranges[keep_mask]
})


constitutive_exons <- unlist(GRangesList(constitutive_exons_by_gene), use.names = TRUE)
constitutive_exons$gene_id <- names(constitutive_exons)
names(constitutive_exons) <- NULL
constitutive_exons <- constitutive_exons[width(constitutive_exons) >= args$min_constitutive_exon_length]

introns <- unlist(GRangesList(introns_by_gene), use.names = TRUE)
introns$gene_id <- names(introns)
names(introns) <- NULL


# The intron table the pipeline reads, in 0-based end-exclusive coordinates (GRanges are 1-based
# and end-inclusive).
intron_table <- function(introns) {
  data.frame(intron_id = introns$intron_id,
             gene_id = introns$gene_id,
             number_in_gene = introns$number_in_gene_5_to_3_prime,
             chromosome = as.character(seqnames(introns)),
             start = start(introns) - 1L,
             end = end(introns),
             strand = as.character(strand(introns)),
             length = width(introns))
}

features_list <- list(
  introns = introns,
  constitutive_exons = constitutive_exons
)

for (feature_name in names(features_list)) {
  features <- features_list[[feature_name]]
  # Constitutive exons overlapping another gene are dropped; introns are blacklisted below instead,
  # after numbering.
  if (feature_name == "constitutive_exons") {
    features <- features[countOverlaps(features, genes, ignore.strand = FALSE) == 1]
  }

  # Assign number in the 5' to 3' direction
  features <- features[order(features$gene_id, start(features), end(features))]
  feature_index_in_gene <- ave(seq_along(features),
                               features$gene_id,
                               FUN = seq_along)
  num_features_in_gene <- ave(seq_along(features),
                              features$gene_id,
                              FUN = length)
  mask_minus_strand <- as.character(strand(features)) == "-"

  features$number_in_gene_5_to_3_prime <- feature_index_in_gene
  features$number_in_gene_5_to_3_prime[mask_minus_strand] <- num_features_in_gene[mask_minus_strand] + 1 - feature_index_in_gene[mask_minus_strand]
  features$name <- paste0(features$gene_id, "_", features$number_in_gene_5_to_3_prime)

  feature_genes <- genes[match(features$gene_id, genes$gene_id)]

  features$mid <- (start(features) + end(features)) / 2
  features$mid_relative_5_to_3_prime <- (features$mid - start(feature_genes)) / width(feature_genes)
  features$mid_relative_5_to_3_prime[mask_minus_strand] <- 1 - features$mid_relative_5_to_3_prime[mask_minus_strand]

  features <- sort(features)


  if (feature_name == "constitutive_exons") {
    mcols(features)$constitutive_exon_id <- features$name
    features$type <- "constitutive_exon"

    rtracklayer::export(features, file.path(output_folder, "constitutive_exons.gtf"), format = "GTF")

  } else if (feature_name == "introns") {
    mcols(features)$intron_id <- features$name
    features$type <- "intron"

    # Blacklisting. The intron numbering / IDs are assigned over the full set before this split,
    # so kept introns keep stable positional IDs (with gaps where introns were blacklisted).
    #
    # Overlapping gene: another gene on the same strand overlaps the intron. Every intron lies
    # within its own gene, so the hits against that gene are dropped.
    overlapping_gene_id <- rep(NA_character_, length(features))
    hits <- findOverlaps(features, genes, ignore.strand = FALSE)
    hits <- hits[features$gene_id[queryHits(hits)] != genes$gene_id[subjectHits(hits)]]
    if (length(hits) > 0) {
      genes_by_intron <- tapply(genes$gene_id[subjectHits(hits)],
                                queryHits(hits),
                                function(gene_ids) paste(sort(unique(gene_ids)), collapse = ","))
      overlapping_gene_id[as.integer(names(genes_by_intron))] <- unname(genes_by_intron)
    }
    is_overlapping_gene <- !is.na(overlapping_gene_id)

    # Alternative TSS: the 3' end lies within tss_blacklist_margin bp upstream of a TSS of the
    # same gene (see TSS computation above).
    alt_tss_transcript <- rep(NA_character_, length(features))
    if (args$tss_blacklist_margin > 0) {
      intron_downstream <- flank(features, width = args$tss_blacklist_margin, start = FALSE)
      hits <- findOverlaps(intron_downstream, tss_points, ignore.strand = FALSE)
      hits <- hits[features$gene_id[queryHits(hits)] == tss_points$gene_id[subjectHits(hits)]]
      if (length(hits) > 0) {
        reason_by_intron <- tapply(names(tss_points)[subjectHits(hits)],
                                   queryHits(hits),
                                   function(tx) paste(sort(unique(tx)), collapse = ","))
        alt_tss_transcript[as.integer(names(reason_by_intron))] <- unname(reason_by_intron)
      }
    }
    is_alt_tss <- !is.na(alt_tss_transcript)

    # Non-canonical acceptor: the gene has a canonical transcript, and none of its introns ends
    # at this one's 3' end or within canonical_acceptor_max_distance bp downstream of it (a
    # single-exon canonical transcript has none). Only downstream is searched: canonical exons
    # are part of the exon union, so a canonical acceptor cannot lie inside the intron. Genes
    # without a canonical transcript are left alone.
    is_non_canonical_acceptor <- rep(FALSE, length(features))
    if (!is.null(canonical_acceptors)) {
      intron_acceptors <- resize(features, width = 1L, fix = "end")
      acceptor_windows <- resize(intron_acceptors, width = args$canonical_acceptor_max_distance + 1L,
                                 fix = "start")
      hits <- findOverlaps(acceptor_windows, canonical_acceptors, ignore.strand = FALSE)
      hits <- hits[features$gene_id[queryHits(hits)] == canonical_acceptors$gene_id[subjectHits(hits)]]
      has_canonical <- features$gene_id %in% canonical_genes
      is_non_canonical_acceptor <- has_canonical & !(seq_along(features) %in% queryHits(hits))
    }

    reason_flags <- cbind(overlapping_gene = is_overlapping_gene,
                          alternative_tss = is_alt_tss,
                          non_canonical_acceptor = is_non_canonical_acceptor)
    blacklist_mask <- rowSums(reason_flags) > 0
    blacklist_reason <- apply(reason_flags[blacklist_mask, , drop = FALSE], 1,
                              function(flags) paste(colnames(reason_flags)[flags], collapse = ";"))
    kept_introns <- features[!blacklist_mask]
    blacklisted_introns <- features[blacklist_mask]
    blacklisted_introns$blacklist_reason <- unname(blacklist_reason)
    blacklisted_introns$overlapping_gene_id <- ifelse(is_overlapping_gene[blacklist_mask],
                                                      overlapping_gene_id[blacklist_mask], "")
    blacklisted_introns$alt_tss_transcript <- ifelse(is_alt_tss[blacklist_mask],
                                                     alt_tss_transcript[blacklist_mask], "")

    message(sprintf(
      paste("Introns: %d total, %d blacklisted (%d overlapping another gene, %d alt-TSS within %d bp",
            "of 3' end, %d non-canonical acceptor beyond %d bp), %d kept."),
      length(features), length(blacklisted_introns), sum(is_overlapping_gene), sum(is_alt_tss),
      args$tss_blacklist_margin, sum(is_non_canonical_acceptor),
      args$canonical_acceptor_max_distance, length(kept_introns)))

    readr::write_tsv(intron_table(kept_introns), file.path(output_folder, "introns.tsv"))
    readr::write_tsv(
      cbind(intron_table(blacklisted_introns),
            as.data.frame(mcols(blacklisted_introns)[, c("blacklist_reason", "overlapping_gene_id",
                                                         "alt_tss_transcript")])),
      file.path(output_folder, "blacklisted_introns.tsv"), na = "")
    rtracklayer::export(kept_introns, file.path(output_folder, "introns.gtf"), format = "GTF")
    rtracklayer::export(blacklisted_introns, file.path(output_folder, "blacklisted_introns.gtf"), format = "GTF")
  }

}

if (length(genomic_features_warnings) > 0) {
  writeLines(genomic_features_warnings, file.path(output_folder, "genomic_features_warning.txt"))
  warning(paste(genomic_features_warnings, collapse = "\n"))
}

