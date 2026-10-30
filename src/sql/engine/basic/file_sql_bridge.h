/*
 * Copyright (c) 2025 OceanBase.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once
#include "sql/engine/basic/file_reader.h"
#include "sql/session/ob_sql_session_info.h"
#include "sql/parser/parse_node.h"
#include "sql/resolver/expr/ob_raw_expr.h"
namespace oceanbase { namespace sql { namespace file_sql {
inline const char *marker() {return "\001FILESQL:";}
inline void pack(std::string &s,const std::string &v) {s+=std::to_string(v.size())+":"+v;}
inline bool unpack(const std::string &s,size_t &p,std::string &v) {
  size_t n=0,start=p;
  while(p<s.size()&&s[p]>='0'&&s[p]<='9'){if(n>16*1024*1024)return false;n=n*10+s[p++]-'0';}
  if(start==p||p==s.size()||s[p++]!=':'||n>s.size()-p)return false;
  v=s.substr(p,n);p+=n;return true;
}
inline std::string encode(const Options &o) {
  std::string s=marker();for(const auto &v:{o.format,o.path,o.nullstr,o.fingerprint})pack(s,v);
  s+=o.header?'1':'0';s+=o.delimiter;s+=o.quote;s+=o.escape;for(const auto &name:o.names)pack(s,name);return s;
}
inline bool decode(const common::ObString &v,Options &o) {
  std::string s(v.ptr(),v.length());if(s.compare(0,strlen(marker()),marker())!=0)return false;
  size_t p=strlen(marker());
  if(!unpack(s,p,o.format)||!unpack(s,p,o.path)||!unpack(s,p,o.nullstr)||!unpack(s,p,o.fingerprint)||s.size()-p<4)return false;
  o.header=s[p++]=='1';o.delimiter=s[p++];o.quote=s[p++];o.escape=s[p++];o.names.clear();
  while(p<s.size()){std::string name;if(!unpack(s,p,name))return false;o.names.push_back(name);}return true;
}
inline bool descriptor(const ObRawExpr *expr,Options &o) {
  return expr && expr->is_const_raw_expr() && static_cast<const ObConstRawExpr*>(expr)->get_value().is_varchar()
    && decode(static_cast<const ObConstRawExpr*>(expr)->get_value().get_string(),o);
}
inline int authorize(ObSQLSessionInfo *session,std::string &root) {
  int ret=OB_SUCCESS;bool enabled=false;common::ObString secure;
  if(!session)ret=OB_ERR_UNEXPECTED;
  else if(OB_FAIL(session->get_sys_variable(share::SYS_VAR_ENABLE_FILE_SQL,enabled))){}
  else if(!enabled){ret=OB_NOT_SUPPORTED;LOG_USER_ERROR(OB_NOT_SUPPORTED,"file SQL is disabled; set enable_file_sql = ON");}
  else if(OB_FAIL(session->get_secure_file_priv(secure))){}
  else {root.assign(secure.ptr(),secure.length());if(root.empty()||lower(root)=="null")ret=OB_ERR_NO_PRIVILEGE;}
  return ret;
}
inline int reader_error(const std::string &error) {
  LOG_USER_ERROR(OB_NOT_SUPPORTED,error.c_str());return OB_NOT_SUPPORTED;
}
inline std::string node_text(const ParseNode *n) {
  if(!n)return "";
  if(n->type_==T_OP_NEG && n->num_child_==1)return "-"+node_text(n->children_[0]);
  if(n->str_value_)return std::string(n->str_value_,n->str_len_);
  if(n->num_child_)return node_text(n->children_[n->num_child_-1]);
  return "";
}
inline int parse_options(const ParseNode &tree,Options &o) {
  std::string fn=lower(node_text(tree.children_[0]));
  if(fn=="read_csv")o.format="csv";else if(fn=="read_json"||fn=="read_ndjson")o.format="json";
  else if(fn=="read_parquet")o.format="parquet";else if(fn=="glob")o.format="glob";
  else return reader_error("unknown file table function");
  const ParseNode *args=tree.children_[1];
  if(!args||args->num_child_<1||args->children_[0]->type_!=T_VARCHAR)return OB_ERR_PARSE_SQL;
  o.path=node_text(args->children_[0]);std::vector<std::string> seen;
  for(int i=1;i<args->num_child_;++i){
    const ParseNode *a=args->children_[i];
    if(!a||a->type_!=T_OP_EQ||a->num_child_!=2)return OB_ERR_PARSE_SQL;
    std::string key=lower(node_text(a->children_[0]));const ParseNode *v=a->children_[1];
    if(std::find(seen.begin(),seen.end(),key)!=seen.end())return OB_ERR_PARSE_SQL;seen.push_back(key);
    std::string value=node_text(v);
    if(key=="sample_size") {if(value!="-1" && !(v->type_==T_INT && v->value_==-1))return reader_error("sample_size only supports -1");}
    else if(key=="header"&&o.format=="csv") {if(v->type_!=T_BOOL)return OB_ERR_PARSE_SQL;o.header=v->value_!=0;}
    else if(key=="nullstr"&&o.format=="csv"&&v->type_==T_VARCHAR)o.nullstr=value;
    else if((key=="delim"||key=="delimiter"||key=="sep"||key=="quote"||key=="escape")&&o.format=="csv"&&v->type_==T_VARCHAR&&value.size()==1) {
      if(key=="quote")o.quote=value[0];else if(key=="escape")o.escape=value[0];else o.delimiter=value[0];
    } else if(key=="format"&&o.format=="json"&&value=="newline_delimited"){}
    else return reader_error("unsupported file reader option");
  }
  if(o.path.find('\0')!=std::string::npos||o.delimiter==o.quote||o.delimiter=='\r'||o.delimiter=='\n')return OB_INVALID_ARGUMENT;
  return OB_SUCCESS;
}
inline common::ObObjType obj_type(Type type) {
  using namespace common;
  switch(type){case INTEGER:return ObIntType;case REAL:return ObDoubleType;case BOOL:return ObTinyIntType;
    case DATE:return ObDateType;case DATETIME:return ObDateTimeType;default:return ObVarcharType;}
}
inline const ParseNode *find_file_table(const ParseNode *node,int depth=0) {
  if(!node||depth>256)return nullptr;
  if(node->type_==T_TABLE_COLLECTION_EXPRESSION&&node->num_child_==4)return node;
  for(int i=0;i<node->num_child_;++i){auto found=find_file_table(node->children_[i],depth+1);if(found)return found;}
  return nullptr;
}
inline std::string hex_string(const std::string &s) {
  const char *hex="0123456789abcdef";std::string result="cast(x'";
  for(unsigned char c:s){result+=hex[c>>4];result+=hex[c&15];}return result+"' as char)";
}
inline int describe(const ParseNode &node,ObSQLSessionInfo *session,std::string &sql) {
  int ret=OB_SUCCESS;Options options;Reader reader;std::string root;
  if(OB_FAIL(authorize(session,root))){}
  else if(OB_FAIL(parse_options(node,options))){}
  else if(!reader.open(options,root))ret=reader_error(reader.error);
  else {
    const char *types[]={"NULL","BIGINT","DOUBLE","BOOLEAN","VARCHAR","DATE","DATETIME"};
    for(const auto &c:reader.columns){
      if(!sql.empty())sql+=" UNION ALL ";
      sql+="SELECT "+hex_string(c.name)+" AS column_name, "+hex_string(types[c.type])+" AS column_type, "+hex_string(c.nullable?"YES":"NO")+" AS `null`, NULL AS `key`, NULL AS `default`, NULL AS extra";
    }
  }return ret;
}
}}}
