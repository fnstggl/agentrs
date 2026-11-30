# eval_E vs eval_F (world 1; 4 paired objectives; code ec90e2709 / ec90e2709)

| measure | eval_E | eval_F | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.250 | 0.250 | +0.000 [+0.000, +0.000], p 1.000 |
| discounted verified return | 0.194 | 0.189 | +0.004 [-0.095, +0.115], p 1.000 |
| final acceptance share | 0.375 | 0.500 | -0.125 [-0.375, +0.000], p 1.000 |
| chosen action is a progress action (all) | 0.224 | 0.202 | +0.022 [-0.078, +0.114], p 0.750 |
| ... ordinary decisions only | 0.224 | 0.202 | +0.022 [-0.078, +0.114], p 0.750 |
| incompatible installs | 4.250 | 3.250 | +1.000 [+0.250, +1.750], p 0.250 |
| dependency failures | 2.250 | 0.250 | +2.000 [+0.500, +3.500], p 0.250 |
| no-op repeats | 0.000 | 0.000 | +0.000 [+0.000, +0.000], p 1.000 |
| inspect actions | 4.000 | 7.500 | -3.500 [-6.000, -1.000], p 0.250 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.194 / 0.189 | 1 / 1 | 0.224 / 0.202 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | user login | 0, 0.00, inspect:auth service=info inspect:cache=info inspect:search index=info inspect:database=info inspect:message queue=info install:web server/nginx=dependency install:search index/elasticsearch=incompatible install:search index/opensearch=incompatible install:search index/meilisearch=installed install: | 0, 0.13, inspect:auth service=info inspect:cache=info inspect:web server=info inspect:search index=info install:search index/meilisearch=installed inspect:web server=info install:web server/nginx=installed install:cache/redis=incompatible install:cache/memcached=installed install:message queue/rabbitmq=incom |
| 1 | full-text search | 1, 0.66, install:message queue/kafka=dependency inspect:search index=info install:search index/elasticsearch=incompatible install:search index/meilisearch=installed install:web server/apache=incompatible install:web server/nginx=installed | 1, 0.50, inspect:search index=info inspect:cache=info install:search index/elasticsearch=incompatible install:search index/opensearch=incompatible install:search index/meilisearch=installed inspect:database=info inspect:web server=info inspect:message queue=info inspect:auth service=info inspect:tls certific |
| 2 | file uploads | 0, 0.00, install:tls certificate/self-signed=dependency install:database/mysql=dependency inspect:web server=info inspect:search index=info install:search index/elasticsearch=incompatible install:search index/meilisearch=installed install:tls certificate/self-signed=dependency install:web server/nginx=instal | 0, 0.00, inspect:object storage=info inspect:auth service=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:web server=info inspect:search index=info inspect:tls certificate=info install:search index/elasticsearch=incompatible install:search index/opensearch=incompatible instal |
| 3 | background jobs | 0, 0.11, inspect:search index=info inspect:message queue=info inspect:database=info inspect:cache=info inspect:auth service=info inspect:web server=info inspect:tls certificate=info inspect:object storage=info install:search index/elasticsearch=incompatible install:search index/opensearch=incompatible instal | 0, 0.13, inspect:message queue=info inspect:cache=info inspect:database=info inspect:auth service=info inspect:tls certificate=info inspect:web server=info install:search index/elasticsearch=incompatible install:search index/opensearch=incompatible install:search index/meilisearch=installed install:web serve |
