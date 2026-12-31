con <- file("target/benchmark.f64", "rb")
rows <- matrix(readBin(con, "double", 4 * 110578, endian = "little"), ncol = 4)
grid <- matrix(readBin(con, "double", 3 * 1024, endian = "little"), nrow = 3)
close(con)
criterion <- function() {
    out <- numeric(ncol(grid))
    for (start in seq(1L, nrow(rows), 4096L)) {
        block <- rows[start:min(start + 4095L, nrow(rows)), ]
        values <- block[, 1:3] %*% grid + block[, 4]
        out <- out + colSums(pmin(values, 0)^2)
    }
    out
}
first <- criterion()
for (run in 1:9) {
    start <- proc.time()[["elapsed"]]
    result <- criterion()
    elapsed <- proc.time()[["elapsed"]] - start
    stopifnot(identical(first, result))
    cat(sprintf("%.17g\n", elapsed * 1000))
}
cat(sprintf("%.17g\n", result), sep = "")
