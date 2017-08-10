## 感謝大家參與和昨天峰哥的說明  特別感謝wush大大每次詳細的回答 

在看這份code卡關了蠻多次的，卡的幾個部分
* binning function
* 後面建模  feature hashing

經過wush大大的回答和大家討論過後，終於大致看懂了！！！
直接跟大家分享我的code  裡面有一些備註 和參考網址

```
library(data.table) #fread()=read.csv()
library(magrittr)
train <- fread("car_trainset.csv")  #data.table::fread("car_trainset.csv")
test <- fread("car_testset.csv")
colnames(train)
#處理時間格式
posixCols <- c("dateCrawled", "dateCreated", "lastSeen")
for(col in posixCols) {
  train[[col]] <- strptime(train[[col]], "%Y-%m-%dT%H:%M:%SZ") %>% as.POSIXct() #as.POSIXct() 比較標準的時間格式  有到秒的資料像點 轉數值很合理
  test[[col]] <- strptime(test[[col]], "%Y-%m-%dT%H:%M:%SZ") %>% as.POSIXct()
}
# numeric -> character
fakeIntCols <- c("monthOfRegistration", "postalCode")
for(col in fakeIntCols) {
  train[[col]] <- as.character(train[[col]])
  test[[col]] <- as.character(test[[col]])
}

#刪掉用不到的變數
invalidCols <- c("id", "nrOfPictures", "seller", "offerType")
for(col in invalidCols) {
  test[[col]] <- train[[col]] <- NULL
}

#把分配變得比較平均
binning <- function(x, breaks = NULL, by = 0.25) {
  if (is.null(breaks)) breaks <- quantile(x) %>% unique()
  result <- cut(x, breaks = breaks, include.lowest = TRUE)
  attr(result, "breaks") <- breaks
  result
}#binning function 就是把數值型態（比例尺度或區間尺度）的資料轉換為類別型態（順序尺度），類似把年齡切成09歲、1019歲... 等區間的動作。
#我實務經驗上，會希望每個區間的資料個數相同，所以這邊運用百分位數(quantile)的概念去切割, by = 0.25就是切割後每一組會有約25%的資料。
#後面的程式碼只是要挑出哪些columns需要做binning。根據我後來跑cross validation的結果，我記得在這個問題上切binning沒什麼好處，預測效果反而變差。


#binningCols <- c("yearOfRegistration", "powerPS", "kilometer", "ad_exist_time", posixCols)
binningCols <- c()
binningColsBy <- list(
  "powerPS" = 0.05
)
for(col in binningCols) 
{
  if (col %in% names(binningColsBy)) 
  {
    by <- binningColsBy[[col]]
  } else 
  {
    by <- 0.25
  }
  train[[col]] <- binning(train[[col]], by = by)
  test[[col]] <- binning(test[[col]], attr(train[[col]], "breaks"))
}

#將時間格式轉成數字格式:時間轉換成numeric的好處就是... 做binning比較簡單吧
posixToNumericCols <- posixCols
for(col in posixToNumericCols) {
  train[[col]] <- as.numeric(train[[col]])
  test[[col]] <- as.numeric(test[[col]])
}



#Feature Hashing "https://www.ptt.cc/bbs/R_Language/M.1439210301.A.8E8.html"~dimension reduction
#在以預測為主的分析，處理大量資料時，如果有大量Categorical Variables，用這個套件可以讓寫code簡單很多（但是準確度會掉一點點）也可以當作一種randomized dimension reduction使用。
#install.packages("FeatureHashing");library(FeatureHashing)
#hashed.model.matrix(f,modle,hash.size,False) %>% as("dgCMatrix")
m.train <- FeatureHashing::hashed.model.matrix(price ~ ., train, hash.size = 2^20)
m.test <- FeatureHashing::hashed.model.matrix(~ ., test, hash.size = 2^20)# 文字會變成用1,0   數字還是數字   2^20~一百萬 記憶體大可以放大一點 但夠大之後再大不會有太大影響
i <- which((rep(1, nrow(m.train)) %*% m.train)@x >=0)   #%*%:矩陣內積  >=0 找colume>=0
#FeatureHashing之後會有一些column中所有資料都是0。所以i那行就是只挑出有1的column（怎麼挑？用線性代數運算），把全0的column刪除
m.train <- m.train[,i]
m.test <- m.test[,i]
data.train <- xgboost::xgb.DMatrix(m.train, label = train$price)

result <- lapply(1:10, function(i) {    #跑10個隨機的model
  params <- list(           #隨機設參數
    "objective" = "reg:linear",
    "max_depth" = rpois(1, 3) + 3,
    eta = runif(1, 0, 1),
    min_child_weight = rpois(1, 1) + 1,
    subsample = runif(1, 0.5, 1),
    colsample_bytree = runif(1, 0.5, 1),
    lambda = ifelse(runif(1, 0, 1) > 0.5, 0, rexp(1)),
    lambda_bias = ifelse(runif(1, 0, 1) > 0.5, 0, rexp(1))#,
    )
  g0 <- xgboost::xgb.cv(  #cv:cross validation
    params = params,
    data = data.train,
    nrounds = 1000,  #跑1000次
    nfold = 5,   #trainset切五份 1:4  不知道怎麼切？？
    showsd = TRUE,
    early_stopping_rounds = 5, #Will train until test_rmse hasn't improved in 5 rounds
    prediction = TRUE
    )
  g <- xgboost::xgb.train(   #不同參數下，g0中表現最好的一個  
    params = params,
    data = data.train,
    nrounds = g0$best_iteration #不用跑到1000次 跑到最好那次就好 -> 快
    )
  list(g = g, g0 = g0)
})
#lapply(1:10,function(i){})
#lapply(1:10,function(i){list(g=1,k=2)})
#summary(g0);str(g0)


saveRDS(result, file = "result-try1.Rds")   #result2 <- readRDS("result-try1.Rds")


#用那10個模型跑出10個train預測的值
m2.train <- lapply(result, function(.) {   #result[[1]]$g0$pred #產生十種預測值
  .$g0$pred
}) %>%
  do.call(what = cbind)    #list ->  matrix  (by cbind)

#用那10個模型跑出10個test預測的值
m2.test <- lapply(result, function(.) {   #result[[1]]$g
  predict(.$g, m.test)
}) %>%
  do.call(what = cbind)


#模型線性組合  用train資料去調10個模型中每個的權重
g2 <- lm(train$price ~ m2.train)  #lm(實際p,預測p)    用回歸看10個隨機模型的權重
#預測  用剛剛的g2的權重去預測
p2 <- m2.test %*% (g2$coef %>% tail(-1)) + g2$coef[1]  #用Ｒ寫回歸  tail(-1)截距

# 
# # g$best_iteration
submission <- data.table::fread("submit.csv")
submission$predict <- p2
# # # readLines("submit.csv", n = 6)
write.csv(submission, file = "try1.csv", quote = FALSE, row.names = FALSE)
```


