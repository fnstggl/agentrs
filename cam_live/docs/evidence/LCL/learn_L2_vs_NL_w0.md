# learn_L2 vs learn_NL (world 0; 8 paired objectives; code 4c5412e78 / cc594b874)

| measure | learn_L2 | learn_NL | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.750 | 0.125 | +0.625 [+0.250, +0.875], p 0.062 |
| discounted verified return | 0.393 | 0.173 | +0.221 [+0.140, +0.306], p 0.008 |
| final acceptance share | 0.875 | 0.500 | +0.375 [+0.188, +0.500], p 0.031 |
| chosen action is a progress action (all) | 0.283 | 0.172 | +0.111 [+0.075, +0.150], p 0.008 |
| ... ordinary decisions only | 0.267 | 0.176 | +0.091 [+0.015, +0.157], p 0.078 |
| ... experiments only | 0.289 | 0.160 | +0.129 [-0.026, +0.257], p 0.156 |
| incompatible installs | 2.125 | 3.625 | -1.500 [-2.875, -0.125], p 0.125 |
| dependency failures | 1.000 | 0.750 | +0.250 [-0.500, +0.875], p 0.766 |
| no-op repeats | 0.500 | 1.125 | -0.625 [-2.000, +0.375], p 0.688 |
| inspect actions | 5.250 | 7.250 | -2.000 [-3.125, -0.875], p 0.031 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.393 / 0.187 | 4 / 0 | 0.242 / 0.174 | alpha 0.871 |
| 4-7 | 0.394 / 0.158 | 2 / 1 | 0.292 / 0.178 | alpha 3.851 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | user login | 1, 0.47, inspect:auth service=info inspect:database=info inspect:tls certificate=info install:search index/opensearch=incompatible inspect:message queue=info install:tls certificate/self-signed=installed install:database/postgres=incompatible install:database/mysql=installed install:auth service/jwt=incompat | 0, 0.19, inspect:message queue=info inspect:database=info inspect:cache=info install:database/sqlite=dependency inspect:search index=info install:message queue/nats=dependency install:search index/meilisearch=incompatible install:search index/elasticsearch=installed inspect:tls certificate=info install:tls c |
| 1 | full-text search | 1, 0.55, inspect:object storage=info inspect:search index=info install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:message queue/rabbitmq=installed inspect:database=info inspect:cache=info install:search index/ope | 0, 0.27, inspect:search index=info inspect:database=info inspect:auth service=info inspect:object storage=info inspect:cache=info inspect:message queue=info install:search index/elasticsearch=installed inspect:tls certificate=info inspect:web server=info install:search index/meilisearch=noop install:search i |
| 2 | file uploads | 1, 0.28, inspect:database=info inspect:cache=info inspect:auth service=info inspect:message queue=info install:auth service/oauth=dependency inspect:tls certificate=info inspect:search index=info install:search index/elasticsearch=installed install:object storage/minio=dependency install:tls certificate/self | 0, 0.11, inspect:database=info inspect:web server=info inspect:cache=info inspect:object storage=info inspect:search index=info inspect:auth service=info inspect:tls certificate=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:search index/elasticsea |
| 3 | background jobs | 1, 0.28, inspect:message queue=info inspect:database=info inspect:cache=info inspect:auth service=info inspect:search index=info inspect:tls certificate=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/elasticsearch= | 0, 0.17, inspect:database=info inspect:web server=info inspect:search index=info inspect:cache=info inspect:object storage=info inspect:message queue=info inspect:auth service=info install:database/postgres=dependency install:tls certificate/letsencrypt=incompatible install:search index/elasticsearch=install |
| 4 | user login | 1, 0.52, inspect:auth service=info inspect:message queue=info inspect:tls certificate=info inspect:database=info install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/jwt=incompatible install:message queue/rabbitmq=dependency install:auth service/oauth=incompatib | 1, 0.28, inspect:message queue=info inspect:tls certificate=info inspect:search index=info inspect:object storage=info inspect:cache=info inspect:auth service=info inspect:web server=info inspect:database=info install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible insta |
| 5 | full-text search | 1, 0.67, inspect:search index=info install:search index/elasticsearch=installed inspect:database=info inspect:database=info inspect:cache=info install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:object storage/minio=installed | 0, 0.22, inspect:tls certificate=info inspect:auth service=info inspect:database=info inspect:cache=info inspect:web server=info inspect:search index=info inspect:message queue=info inspect:object storage=info install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible insta |
| 6 | file uploads | 0, 0.17, inspect:web server=info inspect:tls certificate=info inspect:object storage=info inspect:search index=info inspect:database=info install:tls certificate/letsencrypt=incompatible install:web server/caddy=dependency install:message queue/rabbitmq=dependency install:tls certificate/self-signed=installe | 0, 0.14, install:web server/apache=dependency inspect:tls certificate=info inspect:auth service=info inspect:message queue=info inspect:database=info inspect:object storage=info inspect:cache=info install:search index/meilisearch=incompatible install:tls certificate/self-signed=installed install:web server/n |
| 7 | background jobs | 0, 0.22, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info inspect:web server=info install:search index/elasticsearch=installed install:message queue/rabbitmq=installed install:tls certificate/self-signed=insta | 0, 0.00, inspect:search index=info inspect:cache=info inspect:database=info inspect:object storage=info inspect:tls certificate=info inspect:message queue=info install:search index/meilisearch=incompatible install:search index/elasticsearch=installed inspect:web server=info install:tls certificate/managed=in |
