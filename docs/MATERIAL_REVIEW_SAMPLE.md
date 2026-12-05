# 周期三材料生成器 v1 抽样（2026-11-19，供人工过审）

构成：自然底座（TRAIN 全量）＋构造视图（enumverbal/dateswap/pctswap/nestmerge）。每条构造以自然查询为底座、最小编辑，构造后经解析回验。


## pctswap（259 条）

- **1** target=`od` parent=`apigen:1000`
  - 查询：Calculate the cell density if the OD is 45 percent and the dilution factor is 1000.
  - 金标：{"dilution": "1000", "od": "0.45"}
- **2** target=`area_sq_m` parent=`apigen:10101`
  - 查询：Calculate the resistance of an aluminum wire that is 50 meters long with a cross-sectional area of 20% square meters.
  - 金标：{"area_sq_m": "0.2", "length_m": "50", "material": "aluminum"}
- **3** target=`decay_constant` parent=`apigen:10162`
  - 查询：Calculate the neuronal activity rate for a synaptic input rate of 75 per second, synaptic weight of 0.9, and a decay constant of 8%.
  - 金标：{"decay_constant": "0.08", "synaptic_input_rate": "75", "synaptic_weight": "0.9"}
- **4** target=`decay_constant` parent=`apigen:10194`
  - 查询：Find the neuronal activity rate when the synaptic input rate is 150 inputs per second, the synaptic weight is 1.5, and the decay constant is 15%.
  - 金标：{"decay_constant": "0.15", "synaptic_input_rate": "150", "synaptic_weight": "1.5"}

## dateswap（273 条）

- **1** target=`date` parent=`apigen:10083`
  - 查询：Convert the date '15 March 2023' from 'yyyy-mm-dd' to 'dd-mm-yyyy'
  - 金标：{"date": "2023-03-15", "input_format": "%Y-%m-%d", "output_format": "%d-%m-%Y"}
- **2** target=`checkin` parent=`apigen:10361`
  - 查询：Is the Bayfront Hotel in San Francisco available for January 15, 2024 to 2024-01-20?
  - 金标：{"checkin": "2024-01-15", "checkout": "2024-01-20", "city": "San Francisco", "hotel": "Bayfront Hotel"}
- **3** target=`checkin` parent=`apigen:10451`
  - 查询：What about the Royal Hotel in Paris for a stay from 1 April 2022 to 2022-04-06?
  - 金标：{"checkin": "2022-04-01", "checkout": "2022-04-06", "city": "Paris", "hotel": "Royal Hotel"}
- **4** target=`checkin` parent=`apigen:10531`
  - 查询：Is there a vacancy at the City Center Hotel in Amsterdam from 5 August 2023 to 2023-08-12?
  - 金标：{"checkin": "2023-08-05", "checkout": "2023-08-12", "city": "Amsterdam", "hotel": "City Center Hotel"}

## nestmerge（31 条）

- **1** target=`offset` parent=`apigen:19805`
  - 查询：Search for articles about 'artificial intelligence' in English, excluding specific sources, and starting from offset 20 Together with that, search for songs by the artist 'Taylor Swift' in English and limit the results t
  - 金标：{"exclude_sources": "example3.com,example4.com", "language": "en", "offset": "20,5", "q": "artificial intelligence"}
- **2** target=`limit` parent=`apigen:59369`
  - 查询：Find the top 3 schools within the bounding box {-74.013021, 40.712776, -73.700272, 40.839177} and return the results in English Also, search for 'sustainable fashion' with a limit of 20 results and include related keywor
  - 金标：{"language": "en", "limit": "3,20", "q": "schools", "viewbox": "-74.013021,40.712776,-73.700272,40.83917"}
- **3** target=`offset` parent=`apigen:12965`
  - 查询：List all time zones with an offset of +2 hours in German And list all time zones with a non-daylight savings offset of 2 hours and a daylight savings code of 'PDT'.
  - 金标：{"lang": "de", "offset": "+2,2"}
- **4** target=`days` parent=`apigen:2875`
  - 查询：Fetch the 3-day weather forecast for Paris, France As well, fetch the 5-day weather forecast for Paris, France, including the weather alerts and astronomy data.
  - 金标：{"days": "3,5", "q": "Paris"}

## natural_infer_symbol（4 条）

- **1** target=`None` parent=`None`
  - 查询：Are 'domain1.com', 'domain2.com', and 'domain3.com' available for registration? Additionally, check the status of 'domain4.com'.
  - 金标：{"domain": "domain4.com", "domains": "domain1.com,domain2.com,domain3.com"}
- **2** target=`None` parent=`None`
  - 查询：How many pages of the subdomain blog.example.com are indexed?
  - 金标：{"url": "http://blog.example.com"}
- **3** target=`None` parent=`None`
  - 查询：Search for job opportunities titled 'Data Analyst' in Chicago using the SEO API.
  - 金标：{"query": "Data+Analyst+Chicago"}
- **4** target=`None` parent=`None`
  - 查询：Leaderboard for season 1 of MW2 with top 50 players based on wins.
  - 金标：{"limit": "50", "season": "s1"}

## natural_nested_structure（4 条）

- **1** target=`None` parent=`None`
  - 查询：How many meeting rooms are needed if the meetings are from 9 to 10, 10 to 11, and 11 to 12?
  - 金标：{"intervals": "[[9, 10], [10, 11], [11, 12]]"}
- **2** target=`None` parent=`None`
  - 查询：Plot a histogram for the numbers [10, 20, 30, 40, 50] with 4 bins.
  - 金标：{"bins": "4", "data": "[10, 20, 30, 40, 50]"}
- **3** target=`None` parent=`None`
  - 查询：Perform structural analysis on building 'B123' for floors 5, 10, and 15 in dynamic mode.
  - 金标：{"analysis_mode": "dynamic", "building_id": "B123", "floor_numbers": "[5, 10, 15]"}
- **4** target=`None` parent=`None`
  - 查询：Find the next greater numbers for each element in the list 1, 3, 5, 7, 9.
  - 金标：{"nums": "[1, 3, 5, 7, 9]"}

## natural_infer_number（4 条）

- **1** target=`None` parent=`None`
  - 查询：List movies from the 'Comedy' genre on page 1.
  - 金标：{"page": "1", "with_genres": "35"}
- **2** target=`None` parent=`None`
  - 查询：List MET values for low-intensity activities.
  - 金标：{"intensitylevel": "3"}
- **3** target=`None` parent=`None`
  - 查询：Retrieve the last 100 mass messages from OnlyFans for a user in the 'America/New_York' timezone.
  - 金标：{"apptoken": "token123", "auth_id": "12345", "sess": "session123", "signend": "20231231", "signstart": "20230101", "timezone": "America/New_York", "useragent": "Mozilla/5.0", "xbc"
- **4** target=`None` parent=`None`
  - 查询：Retrieve the third page of scores from the FluentMe API with 2 entries per page.
  - 金标：{"page": "3", "per_page": "2"}

## natural_transform（4 条）

- **1** target=`None` parent=`None`
  - 查询：I want to see all the country names from the radio API, but only the first 200 and from the second page, please.
  - 金标：{"limit": "200", "page": "2"}
- **2** target=`None` parent=`None`
  - 查询：I'm a 40-year-old male, 175 cm tall, and weigh 75 kg. I'm very active, always on my feet at work and play soccer twice a week. I want to lose weight. What should my daily calorie intake and macronutrient distribution loo
  - 金标：{"activity_level": "4", "age": "40", "goal": "lose", "height_cm": "175", "sex": "male", "weight_kg": "75"}
- **3** target=`None` parent=`None`
  - 查询：Can you get the first 30 products from the 'Home Appliances' category?
  - 金标：{"category": "Home Appliances", "limit": "30", "skip": "0"}
- **4** target=`None` parent=`None`
  - 查询：Get short information for the staff members with IDs 1122, 3344, and 5566 in the 'com' domain.
  - 金标：{"domain": "com", "ids": "1122,3344,5566"}

## natural_inclusion（4 条）

- **1** target=`None` parent=`None`
  - 查询：I want to see all the country names from the radio API, but only the first 200 and from the second page, please.
  - 金标：{"limit": "200", "page": "2"}
- **2** target=`None` parent=`None`
  - 查询：Retrieve the list of hosts that ran an EcoIndex analysis using version v0, without any specific filter, and show the first 100 entries.
  - 金标：{"size": "100", "version": "v0"}
- **3** target=`None` parent=`None`
  - 查询：Fetch the exchanges for Dogecoin with a volume offset of 20 and limit of 30.
  - 金标：{"limit": "30", "offset": "20", "uuid": "D6yCJVkR6vCXv"}
- **4** target=`None` parent=`None`
  - 查询：What are the latest standings in Serie A?
  - 金标：{}