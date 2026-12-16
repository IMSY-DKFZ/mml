# mml-sql

This plugin adds persistence and multi-node support to the hyperparameter optimization of `mml`, by storing optuna 
studies in a MySQL database.

## Installation

```bash
pip install mml-sql mysqlclient
```

You also need to prepare the MySQL backend and add some information to your `mml.env` file.

### Set up the MySQL database

Install MySQL and enter an interactive MySQL session:

```bash
sudo apt-get install mysql-server default-libmysqlclient-dev
sudo mysql -u root -p
```

Create a MySQL user and database (you can use different names for database, user and password):

```text
mysql> CREATE DATABASE IF NOT EXISTS mml_hpo;
mysql> CREATE USER 'mml_user'@'%' IDENTIFIED WITH mysql_native_password BY 'password123';
mysql> GRANT ALL PRIVILEGES ON mml_hpo.* TO 'mml_user'@'%';
mysql> FLUSH PRIVILEGES;
```

### Set up secrets

This plugin expects the following secrets in the `mml.env` file (adapt to your previously chosen values):

```bash
export MML_MYSQL_USER=mml_user
export MML_MYSQL_PW=password123
export MML_MYSQL_PORT=3306
export MML_HOSTNAME_OF_MYSQL_HOST=localhost
export MML_MYSQL_DATABASE=mml_hpo
```

### Grant access to other workstations

This part is optional and only required if you want other machines to access your local database (e.g. from a remote 
cluster):

```bash
sudo nano /etc/mysql/mysql.conf.d/mysqld.cnf
# change the line 'bind-adress = ...' to be a comment by adding a hashtag in front
# do not forget to save changes!
service mysql restart
```

## Usage

Instead of `hpo=default` just use `hpo=sql` when starting your `mml ... --multirun`.

One big advantage of the MySQL backend is the possibility of starting multiple jobs on different nodes in parallel, 
while aggregating results automatically. To attach another run to the same optuna study, its study name has to be 
passed as unique identifier. The study name is created from the first call and if not specified from the CLI 
(`hydra.sweeper.study_name=MY_HPO_STUDY`) follows the default pattern `{proj}_${now:%Y-%m-%d_%H-%M-%S}` (e.g. 
`MY_HPO_PROJ_2021-06-29_09-58-42`). The study name is logged at the very beginning of a run. Attaching another run to 
the same study works as follows:

```bash
mml MODE_WITH_RETURN_VALUE proj=MY_HPO_PROJ hpo=sql hydra.sweeper.study_name=MY_HPO_PROJ_2021-06-29_09-58-42 search_space=MY_SEARCH_SPACE --multirun
```

The current status of the study, including top results, can be viewed with the `info` mode:

```bash
mml info proj=MY_HPO_PROJ hpo=sql mode.study_name=MY_HPO_PROJ_2021-06-29_09-58-42 tasks=none
```

After the study has run, you may want to use the best parameters it found. You may either manually create a config 
file with the parameters shown by the `info` mode, or use the `use_best_params` functionality:

```bash
mml PROBABLY_SAME_MODE proj=ANY_PROJ use_best_params=STUDY_NAME
```

Note that these parameters are applied last after hydra config compilation and overwrite any other given config 
values. So if a search space comprised `example.parameter`, providing both `example.parameter=42` and 
`use_best_params` will ignore the given value of 42.

## Further information

Since `mysqlclient` has a GPL-2.0 license this feature is outsourced to a plugin instead of `mml-core`. See also the
[changelog](https://github.com/IMSY-DKFZ/mml/blob/main/plugins/sql/CHANGELOG.md).
