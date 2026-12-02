# Step 0: extract Ukraine from the WVS Trend File 1981-2022 (v4.1)
# Source: https://www.worldvaluessurvey.org/WVSEVStrend.jsp  (free download, R .rds)
# doi:10.14281/18241.27
# The raw file is NOT stored in this repository (size + conditions of use).
# Put the downloaded file into data/ and run:  Rscript extract_ukraine.R

d <- readRDS("data/Trends_VS_1981_2022_Rds_v4_1_2.rds")
keep <- c("S002VS", "S003", "S017", "S020", "X002", "X003",
          "F050", "F025", "F028", "F063")
u <- d[d$S003 == 804, intersect(keep, names(d))]   # 804 = Ukraine
write.csv(u, "data/ukraine_wvs.csv", row.names = FALSE)
print(table(u$S020))
